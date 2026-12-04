from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, UploadFile, File
from .schemas import PredictionResponse
from .inference import ImageDetector, MAX_FILE_SIZE
from fastapi import HTTPException
from .exceptions import InvalidImageError, InferenceError
import logging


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

    app.state.detector = ImageDetector(ARTIFACT_DIR)

    logger.info("Inference engine loaded successfully.")

    yield

    logger.info("Application shutting down.")


app = FastAPI(
    title="AI-Generated Image Detector",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/")
def root():
    return {"message": "AI-Generated Image Detector API"}


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": hasattr(app.state, "detector")
    }



@app.post("/predict", response_model=PredictionResponse)
def predict(file: UploadFile = File(...)):
    image_bytes = file.file.read(MAX_FILE_SIZE + 1)

    if len(image_bytes) > MAX_FILE_SIZE:
        logger.warning("Oversized image rejected.")

        raise HTTPException(
            status_code=413,
            detail="Image exceeds the maximum file size of 10 MiB."
        )

    try:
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
