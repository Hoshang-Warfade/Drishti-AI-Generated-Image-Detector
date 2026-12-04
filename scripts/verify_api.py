from fastapi.testclient import TestClient
from backend.app.main import app
from pathlib import Path
import json
import numpy as np
from io import BytesIO
from PIL import Image
from unittest.mock import patch

from backend.app.exceptions import InferenceError
from backend.app.inference import MAX_FILE_SIZE

REFERENCE_DIR = Path(__file__).resolve().parents[1] / "artifacts" / "reference_test"

with TestClient(app) as client:
    #root endpoint
    response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {
        "message": "AI-Generated Image Detector API"
    }

    print("PASSED: Root endpoint")

    #health endpoint
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy",
        "model_loaded": True
    }

    print("PASSED: Health endpoint")


    #Reference image prediction
    image_path = REFERENCE_DIR / "sample_image.png"

    expected = json.loads(
        (REFERENCE_DIR / "expected_output.json").read_text()
    )

    with image_path.open("rb") as image:
        response = client.post(
            "/predict",
            files={
                "file": ("sample_image.png", image, "image/png")
            }
        )

    assert response.status_code == 200
    
    result = response.json()
    
    assert result["label"] == expected["label"]
    
    assert np.isclose(
                result["ai_score"],
                expected["ai_score"],
                atol=1e-6,
                rtol=1e-4
            )
    
    print("PASSED: Valid image prediction")


    # Missing image testing
    response = client.post("/predict")

    assert response.status_code == 422

    print("PASSED: Missing image")


   #Empty image testing
    response = client.post(
        "/predict",
        files={
            "file": ("empty.png", b"", "image/png")
        }
    )

    assert response.status_code == 400

    assert response.json() == {
        "detail": "Image file is empty."
    }

    print("PASSED: Empty image")



        # Invalid image
    response = client.post(
        "/predict",
        files={"file": ("invalid.png", b"Not an image", "image/png")}
    )

    assert response.status_code == 400
    assert response.json() == {
        "detail": "Invalid or corrupted image."
    }

    print("PASSED: Invalid image")


    # Unsupported image format
    buffer = BytesIO()
    Image.new("RGB", (100, 100)).save(buffer, format="BMP")

    response = client.post(
        "/predict",
        files={"file": ("image.bmp", buffer.getvalue(), "image/bmp")}
    )

    assert response.status_code == 400
    assert response.json() == {
        "detail": "Unsupported image format."
    }

    print("PASSED: Unsupported image format")


    # Corrupted image
    corrupted_bytes = image_path.read_bytes()[:32]

    response = client.post(
        "/predict",
        files={"file": ("corrupted.png", corrupted_bytes, "image/png")}
    )

    assert response.status_code == 400
    assert response.json() == {
        "detail": "Invalid or corrupted image."
    }

    print("PASSED: Corrupted image")


    # Animated image
    frame1 = Image.new("RGB", (100, 100), "red")
    frame2 = Image.new("RGB", (100, 100), "blue")

    buffer = BytesIO()

    frame1.save(
        buffer,
        format="WEBP",
        save_all=True,
        append_images=[frame2],
        duration=100,
        loop=0
    )

    response = client.post(
        "/predict",
        files={"file": ("animated.webp", buffer.getvalue(), "image/webp")}
    )

    assert response.status_code == 400
    assert response.json() == {
        "detail": "Animated images are not supported."
    }

    print("PASSED: Animated image")


    # Excessive image resolution
    buffer = BytesIO()
    Image.new("RGB", (6000, 5000)).save(buffer, format="PNG")

    response = client.post(
        "/predict",
        files={"file": ("large.png", buffer.getvalue(), "image/png")}
    )

    assert response.status_code == 400
    assert response.json() == {
        "detail": "Image resolution is too large."
    }

    print("PASSED: Excessive image resolution")


    # Oversized file
    oversized_bytes = b"x" * (MAX_FILE_SIZE + 1)

    response = client.post(
        "/predict",
        files={"file": ("oversized.png", oversized_bytes, "image/png")}
    )

    assert response.status_code == 413
    assert response.json() == {
        "detail": "Image exceeds the maximum file size of 10 MiB."
    }

    print("PASSED: Oversized file")


    # Internal inference failure
    with patch.object(
        app.state.detector,
        "predict",
        side_effect=InferenceError("Simulated inference failure.")
    ):
        with image_path.open("rb") as image:
            response = client.post(
                "/predict",
                files={"file": ("sample_image.png", image, "image/png")}
            )

        assert response.status_code == 500
        assert response.json() == {
            "detail": "Image prediction failed."
        }

    print("PASSED: Internal inference failure")

    print("\nAll API tests passed.")