import json
from pathlib import Path

import numpy as np

from backend.app.inference import ImageDetector

artifact_dir = Path(__file__).resolve().parents[1] / "artifacts"
reference_dir = artifact_dir / "reference_test"

detector = ImageDetector(artifact_dir)

image_bytes = (reference_dir / "sample_image.png").read_bytes()

expected_embedding = np.load(
    reference_dir / "expected_embedding.npy"
)

expected = json.loads(
    (reference_dir / "expected_output.json").read_text()
)

embedding = detector._extract_embedding(image_bytes)
result = detector.predict(image_bytes)

assert embedding.shape == expected_embedding.shape == (1, 512)
assert np.isfinite(embedding).all()

max_difference = np.max(np.abs(embedding - expected_embedding))

assert max_difference <= 1e-5
assert np.isclose(
    result["ai_score"],
    expected["ai_score"],
    atol=1e-6,
    rtol=1e-4
)
assert result["label"] == expected["label"]

print("Maximum embedding difference:", max_difference)
print("Expected prediction:", expected["label"])
print("Actual prediction:", result["label"])
print("Expected score:", expected["ai_score"])
print("Actual score:", result["ai_score"])
print("Regression test passed.")