import json
from pathlib import Path

import numpy as np

from artifacts.preprocessing_reference import (
    load_components,
    predict_image
)

artifact_dir = Path(__file__).resolve().parents[1] / "artifacts"
reference_dir = artifact_dir / "reference_test"

backbone, converter, classifier = load_components()

image_bytes = (reference_dir / "sample_image.png").read_bytes()

actual = predict_image(
    image_bytes, backbone, converter, classifier
)

with open(reference_dir / "expected_output.json") as f:
    expected = json.load(f)

print("Expected label:", expected["label"])
print("Actual label:", actual["label"])

print("Expected score:", expected["ai_score"])
print("Actual score:", actual["ai_score"])

score_matched = np.isclose(
    actual["ai_score"],
    expected["ai_score"],
    atol=1e-6,
    rtol=1e-4
)

label_matched = actual["label"] == expected["label"]

print("Score matched:", score_matched)
print("Label matched:", label_matched)

assert score_matched and label_matched

print("Reference inference passed.")