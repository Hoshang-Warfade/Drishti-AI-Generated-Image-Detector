from pathlib import Path

from inference import ImageDetector


EXPERIMENT_DIR = Path(__file__).resolve().parent
IMAGE_PATH = EXPERIMENT_DIR / "test_image.jpg"


# Initialize detector once
detector = ImageDetector()


# First prediction
result1 = detector.predict(IMAGE_PATH)

print("\nFirst prediction:")
print(result1)


# Second prediction using the same detector
result2 = detector.predict(IMAGE_PATH)

print("\nSecond prediction:")
print(result2)