import json
from pathlib import Path

import keras
import numpy as np

artifact_dir = Path(__file__).resolve().parents[1] / "artifacts"

classifier = keras.models.load_model(
    artifact_dir / "experiment_d_best.keras",
    compile=False
)

embedding = np.load(
    artifact_dir / "reference_test/expected_embedding.npy"
)

with open(artifact_dir / "reference_test/expected_output.json") as f:
    expected = json.load(f)

score = float(classifier(embedding, training=False).numpy().item())
expected_score = expected["ai_score"]

print("Embedding shape:", embedding.shape)
print("Expected score:", expected_score)
print("Actual score:", score)
print("Absolute difference:", abs(score - expected_score))
print("Score matched:", np.isclose(
    score, expected_score, atol=1e-6, rtol=1e-4
))