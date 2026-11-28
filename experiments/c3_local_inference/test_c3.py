from pathlib import Path

import keras
import numpy as np
import json

# Locate the saved classifier
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "c3_mlp_best.keras"

# Load the trained C3 classifier
print("Loading C3 classifier...")

model = keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print("C3 classifier loaded successfully!")

# Inspect expected input and output dimensions
print("Input shape:", model.input_shape)
print("Output shape:", model.output_shape)

# Create one synthetic 512-dimensional embedding
dummy_embedding = np.zeros((1, 512), dtype=np.float32)

# Run inference
score = model.predict(dummy_embedding, verbose=0)

print("Prediction shape:", score.shape)
print("Model score:", float(score[0, 0]))




# Load the saved selective classification policy
POLICY_PATH = BASE_DIR / "models" / "c3_selective_policy.json"

with open(POLICY_PATH, "r", encoding="utf-8") as file:
    policy = json.load(file)

print("\nSelective policy contents:")
print(policy)


# Extract thresholds from the saved policy
lower_threshold = policy["lower_threshold"]
upper_threshold = policy["upper_threshold"]

def classify_score(score):
    if score < lower_threshold:
        return "Real"

    elif score >= upper_threshold:
        return "AI-generated"

    else:
        return "Can't Say"


# Test the classification policy
test_scores = [0.001, 0.5, 0.98]

for score in test_scores:
    prediction = classify_score(score)
    print(f"Score: {score:.4f} -> {prediction}")