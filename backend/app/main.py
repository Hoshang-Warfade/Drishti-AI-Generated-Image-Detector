import logging
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock, BoundedSemaphore

from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.responses import JSONResponse

from .schemas import PredictionResponse
from .inference import ImageDetector, MAX_FILE_SIZE
from .exceptions import InvalidImageError, InferenceError


MAX_REQUEST_SIZE = 11 * 1024 * 1024
MAX_CONCURRENT_REQUESTS = 5

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logging.getLogger("watchfiles").setLevel(logging.WARNING)

logger = logging.getLogger(__name__)


ARTIFACT_DIR = Path(__file__).resolve().parents[2] / "artifacts"


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading inference engine...")

    try:
        app.state.detector = ImageDetector(ARTIFACT_DIR)
        app.state.inference_lock = Lock()

        app.state.prediction_slots = BoundedSemaphore(
            MAX_CONCURRENT_REQUESTS
        )

    except Exception:
        logger.critical(
            "Failed to initialize inference engine.",
            exc_info=True
        )
        raise

    logger.info("Inference engine loaded successfully.")

    yield

    logger.info("Application shutting down.")


app = FastAPI(
    title="AI-Generated Image Detector",
    version="1.0.0",
    lifespan=lifespan
)

@app.middleware("http")
async def log_oversized_requests(request: Request, call_next):
    response = await call_next(request)

    if response.status_code == 413:
        logger.warning(
            "Upload size limit exceeded: %s %s",
            request.method,
            request.url.path
        )

    return response


@app.middleware("http")
async def limit_prediction_requests(request: Request, call_next):

    if request.method != "POST" or request.url.path != "/predict":
        return await call_next(request)

    semaphore = request.app.state.prediction_slots

    if not semaphore.acquire(blocking=False):
        logger.warning("Prediction request rejected: server busy.")

        return JSONResponse(
            status_code=503,
            content={
                "detail": "Server is busy. Please try again later."
            }
        )

    try:
        return await call_next(request)

    finally:
        semaphore.release()



@app.get("/")
async def root():
    return {"message": "AI-Generated Image Detector API"}


@app.get(
    "/health",
    responses={
        503: {"description": "Service unavailable"}
    }
)
async def health():
    model_loaded = getattr(app.state, "detector", None) is not None
    lock_initialized = getattr(app.state, "inference_lock", None) is not None
    slots_initialized = getattr(app.state, "prediction_slots", None) is not None

    if not model_loaded or not lock_initialized or not slots_initialized:
        logger.error(
            "Application not ready. Model loaded: %s, "
            "Lock initialized: %s, Prediction slots initialized: %s",
            model_loaded,
            lock_initialized,
            slots_initialized
        )

        return JSONResponse(
            status_code=503,
            content={
                "status": "unavailable",
                "model_loaded": model_loaded
            }
        )

    return {
        "status": "healthy",
        "model_loaded": True
    }

@app.post(
    "/predict",
    response_model=PredictionResponse,
    max_body_size=MAX_REQUEST_SIZE,
    responses={
        400: {"description": "Invalid image"},
        413: {"description": "Upload size limit exceeded"},
        500: {"description": "Internal inference failure"},
        503: {"description": "Server busy"}
    }
)
def predict(file: UploadFile = File(...)):
    try:
        image_bytes = file.file.read(MAX_FILE_SIZE + 1)
    finally:
        file.file.close()

    if len(image_bytes) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Image exceeds the maximum file size of 10 MiB."
        )

    try:
        with app.state.inference_lock:
            result = app.state.detector.predict(image_bytes)

    except InvalidImageError as exc:
        logger.warning("Invalid image rejected: %s", exc)

        raise HTTPException(
            status_code=400,
            detail=str(exc)
        ) from exc

    except InferenceError as exc:
        logger.exception("Image prediction failed.")

        raise HTTPException(
            status_code=500,
            detail="Image prediction failed."
        ) from exc

    logger.info("Image prediction completed successfully.")

    return result
