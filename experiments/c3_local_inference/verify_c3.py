from pathlib import Path

import keras
import numpy as np
import pandas as pd


# 1. Define paths
BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "c3_mlp_best.keras"
VERIFY_DIR = BASE_DIR / "verification"


# 2. Load reference data
data = np.load(VERIFY_DIR / "c3_val_embeddings.npz")

X = data["X"]
y = data["y"]

scores_df = pd.read_csv(
    VERIFY_DIR / "c3_validation_scores.csv"
)

reference_scores = scores_df["c3_score"].to_numpy()


# 3. Verify dimensions and label alignment
assert X.shape == (1000, 512)
assert len(reference_scores) == len(X)

assert np.array_equal(
    y,
    scores_df["true_label"].to_numpy()
)


# 4. Load the trained C3 classifier
print("Loading C3 classifier...")

model = keras.models.load_model(
    MODEL_PATH,
    compile=False
)


# 5. Generate local predictions
print("Generating local predictions...")

local_scores = model.predict(
    X,
    batch_size=64,
    verbose=0
).reshape(-1)


# 6. Compare with Kaggle scores
absolute_errors = np.abs(
    local_scores - reference_scores
)

print("\nNumerical consistency results:")
print("Samples compared:", len(X))

print("Mean absolute error:", absolute_errors.mean())
print("Maximum absolute error:", absolute_errors.max())

print("\nFirst five comparisons:")

for i in range(5):
    print(
        f"Sample {i}: "
        f"Kaggle={reference_scores[i]:.8f}, "
        f"Local={local_scores[i]:.8f}, "
        f"Difference={absolute_errors[i]:.8f}"
    )