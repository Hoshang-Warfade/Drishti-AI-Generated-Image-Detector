from pathlib import Path

import numpy as np

from artifacts.preprocessing_reference import (
    load_components,
    extract_embedding
)

artifact_dir = Path(__file__).resolve().parents[1] / "artifacts"
reference_dir = artifact_dir / "reference_test"

backbone, converter, _ = load_components()

image_bytes = (reference_dir / "sample_image.png").read_bytes()

actual = extract_embedding(image_bytes, backbone, converter)
expected = np.load(reference_dir / "expected_embedding.npy")

assert actual.shape == expected.shape == (1, 512)
assert np.isfinite(actual).all()

difference = np.abs(actual - expected)

cosine_similarity = np.dot(
    actual.flatten(), expected.flatten()
) / (np.linalg.norm(actual) * np.linalg.norm(expected))

print("Actual shape:", actual.shape)
print("Expected shape:", expected.shape)
print("Maximum absolute difference:", difference.max())
print("Mean absolute difference:", difference.mean())
print("Cosine similarity:", cosine_similarity)