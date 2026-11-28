from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
VERIFY_DIR = BASE_DIR / "verification"

# Inspect saved NumPy archive
data = np.load(VERIFY_DIR / "c3_val_embeddings.npz")

print("NPZ contents:")
for key in data.files:
    print(key, data[key].shape, data[key].dtype)

# Inspect Kaggle reference scores
scores = pd.read_csv(
    VERIFY_DIR / "c3_validation_scores.csv"
)

print("\nCSV columns:")
print(scores.columns.tolist())

print("\nFirst five rows:")
print(scores.head())

print("\nTotal CSV rows:", len(scores))


# Compare ground-truth labels row by row
npz_labels = data["y"]
csv_labels = scores["true_label"].to_numpy()

labels_match = np.array_equal(npz_labels, csv_labels)

print("\nLabel alignment check:")
print("All labels match:", labels_match)

if not labels_match:
    mismatch_indices = np.flatnonzero(
        npz_labels != csv_labels
    )

    print("Number of mismatches:", len(mismatch_indices))
    print("First mismatches:", mismatch_indices[:10])