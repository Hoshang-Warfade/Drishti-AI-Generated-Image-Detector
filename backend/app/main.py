from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, UploadFile, File
from .schemas import PredictionResponse

from .inference import ImageDetector


ARTIFACT_DIR = Path(__file__).resolve().parents[2] / "artifacts"


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Loading inference engine...")

    app.state.detector = ImageDetector(ARTIFACT_DIR)

    print("Inference engine loaded successfully.")

    yield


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
    image_bytes = file.file.read()

    result = app.state.detector.predict(image_bytes)

    return result