from pathlib import Path
from unittest.mock import patch

import numpy as np

from backend.app.inference import ImageDetector
from backend.app.exceptions import InferenceError


artifact_dir = Path(__file__).resolve().parents[1] / "artifacts"

detector = ImageDetector(artifact_dir)

image_bytes = (
    artifact_dir / "reference_test" / "sample_image.png"
).read_bytes()


def expect_inference_error(name):
    try:
        detector.predict(image_bytes)
    except InferenceError as exc:
        print(f"PASSED: {name} - {exc}")
    else:
        raise AssertionError(f"FAILED: {name}")


for value in [np.nan, np.inf, -np.inf]:
    embedding = np.zeros((1, 512), dtype=np.float32)
    embedding[0, 0] = value

    with patch.object(
        detector.backbone,
        "get_vision_embeddings",
        return_value=embedding
    ):
        expect_inference_error(f"Embedding containing {value}")


for score in [np.nan, np.inf, -np.inf, -0.1, 1.1]:
    with patch.object(
        detector,
        "classifier",
        return_value=np.array([[score]])
    ):
        expect_inference_error(f"Invalid score {score}")


print("All numerical validation tests passed.")