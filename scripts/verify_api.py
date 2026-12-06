import json
from pathlib import Path
from io import BytesIO
from unittest.mock import patch

import numpy as np
from PIL import Image
from fastapi.testclient import TestClient

from backend.app.main import app, MAX_CONCURRENT_REQUESTS
from backend.app.exceptions import InferenceError
from backend.app.inference import MAX_FILE_SIZE


REFERENCE_DIR = (
    Path(__file__).resolve().parents[1]
    / "artifacts"
    / "reference_test"
)


with TestClient(app) as client:

    # Root endpoint
    response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {
        "message": "AI-Generated Image Detector API"
    }

    print("PASSED: Root endpoint")


    # Health endpoint
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy",
        "model_loaded": True
    }

    print("PASSED: Health endpoint")


    # Detector unavailable
    with patch.object(app.state, "detector", None):
        response = client.get("/health")

        assert response.status_code == 503
        assert response.json() == {
            "status": "unavailable",
            "model_loaded": False
        }

    print("PASSED: Health endpoint - detector unavailable")


    # Inference lock unavailable
    with patch.object(app.state, "inference_lock", None):
        response = client.get("/health")

        assert response.status_code == 503
        assert response.json() == {
            "status": "unavailable",
            "model_loaded": True
        }

    print("PASSED: Health endpoint - lock unavailable")


    # Prediction slots unavailable
    with patch.object(app.state, "prediction_slots", None):
        response = client.get("/health")

        assert response.status_code == 503
        assert response.json() == {
            "status": "unavailable",
            "model_loaded": True
        }

    print("PASSED: Health endpoint - prediction slots unavailable")


    # Reference image prediction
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


    # Missing image
    response = client.post("/predict")

    assert response.status_code == 422

    print("PASSED: Missing image")


    # Empty image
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
        files={
            "file": (
                "invalid.png",
                b"Not an image",
                "image/png"
            )
        }
    )

    assert response.status_code == 400
    assert response.json() == {
        "detail": "Unsupported or invalid image format."
    }

    print("PASSED: Invalid image")


    # Unsupported image format
    buffer = BytesIO()

    with Image.new("RGB", (100, 100)) as image:
        image.save(buffer, format="BMP")

    response = client.post(
        "/predict",
        files={
            "file": (
                "image.bmp",
                buffer.getvalue(),
                "image/bmp"
            )
        }
    )

    assert response.status_code == 400
    assert response.json() == {
        "detail": "Unsupported or invalid image format."
    }

    print("PASSED: Unsupported image format")


    # Corrupted image
    buffer = BytesIO()

    with Image.new("RGB", (100, 100), "red") as image:
        image.save(buffer, format="PNG")

    png_bytes = buffer.getvalue()

    # Preserve the PNG header but truncate the image data.
    idat_position = png_bytes.index(b"IDAT")
    corrupted_bytes = png_bytes[:idat_position + 4 + 8]

    # Verify that the test image can be identified,
    # but cannot be decoded successfully.
    with Image.open(
        BytesIO(corrupted_bytes),
        formats=("PNG",)
    ) as image:

        assert image.format == "PNG"

        try:
            image.load()
        except OSError:
            pass
        else:
            raise AssertionError(
                "Expected corrupted image decoding to fail."
            )

    response = client.post(
        "/predict",
        files={
            "file": (
                "corrupted.png",
                corrupted_bytes,
                "image/png"
            )
        }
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
        files={
            "file": (
                "animated.webp",
                buffer.getvalue(),
                "image/webp"
            )
        }
    )

    assert response.status_code == 400
    assert response.json() == {
        "detail": "Animated images are not supported."
    }

    print("PASSED: Animated image")


    # Excessive image resolution
    buffer = BytesIO()

    with Image.new("RGB", (6000, 5000)) as image:
        image.save(buffer, format="PNG")

    response = client.post(
        "/predict",
        files={
            "file": (
                "large.png",
                buffer.getvalue(),
                "image/png"
            )
        }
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
        files={
            "file": (
                "oversized.png",
                oversized_bytes,
                "image/png"
            )
        }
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
                files={
                    "file": ("sample_image.png", image, "image/png")
                }
            )

        assert response.status_code == 500
        assert response.json() == {
            "detail": "Image prediction failed."
        }

    print("PASSED: Internal inference failure")


    # Lock recovery after inference failure
    assert not app.state.inference_lock.locked()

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

    assert not app.state.inference_lock.locked()

    print("PASSED: Lock recovery after inference failure")


    # Oversized request body
    oversized_body = b"x" * (12 * 1024 * 1024)

    response = client.post(
        "/predict",
        files={
            "file": (
                "large.png",
                oversized_body,
                "image/png"
            )
        }
    )

    assert response.status_code == 413

    assert (
        "Image exceeds the maximum file size of 10 MiB."
        not in response.text
    )

    print("PASSED: Oversized request body")


    # Server overload rejection
    semaphore = app.state.prediction_slots
    acquired = 0

    try:
        for _ in range(MAX_CONCURRENT_REQUESTS):
            if not semaphore.acquire(blocking=False):
                raise AssertionError(
                    "Expected a free prediction slot."
                )

            acquired += 1

        with image_path.open("rb") as image:
            response = client.post(
                "/predict",
                files={
                    "file": ("sample_image.png", image, "image/png")
                }
            )

        assert response.status_code == 503
        assert response.json() == {
            "detail": "Server is busy. Please try again later."
        }

        response = client.get("/health")

        assert response.status_code == 200

    finally:
        for _ in range(acquired):
            semaphore.release()

    print("PASSED: Server overload rejection")


    # Recovery after server overload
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

    print("PASSED: Recovery after server overload")

    print("\nAll 19 API tests passed.")