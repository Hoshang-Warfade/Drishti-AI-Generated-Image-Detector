
from pathlib import Path
import time
import statistics

from inference import ImageDetector


# --------------------------------------------------
# 1. Configure paths
# --------------------------------------------------

EXPERIMENT_DIR = Path(__file__).resolve().parent
IMAGE_DIR = EXPERIMENT_DIR / "test_images"

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# User-provided ground truth for the original 17 images.
REAL_IMAGE_IDS = {1, 3, 7, 9, 10, 11, 12, 13}
GROUND_TRUTH = {
    str(image_id): "Real" if image_id in REAL_IMAGE_IDS else "AI-generated"
    for image_id in range(1, 18)
}


# --------------------------------------------------
# 2. Discover images automatically
# --------------------------------------------------

if not IMAGE_DIR.exists():
    raise FileNotFoundError(
        f"Test images folder not found: {IMAGE_DIR}"
    )

image_paths = sorted(
    path for path in IMAGE_DIR.iterdir()
    if path.is_file()
    and path.suffix.lower() in SUPPORTED_EXTENSIONS
)

if not image_paths:
    raise ValueError(
        "No supported images found in test_images/"
    )

print(f"\nFound {len(image_paths)} images for testing.")

print("\n--- Ground Truth Summary ---")
for label in ["Real", "AI-generated", "Unknown"]:
    count = sum(
        GROUND_TRUTH.get(path.stem.lstrip("0"), "Unknown") == label
        for path in image_paths
    )
    if count:
        print(f"{label}: {count}")


# --------------------------------------------------
# 3. Initialize the detector once
# --------------------------------------------------

print("\nInitializing ImageDetector...")

detector = ImageDetector()


# --------------------------------------------------
# 4. Run batch inference
# --------------------------------------------------

print("\n--- Batch Inference Results ---")

results = []
failed_images = []

for image_path in image_paths:

    ground_truth = GROUND_TRUTH.get(image_path.stem.lstrip("0"), "Unknown")
    start = time.perf_counter()

    try:
        result = detector.predict(image_path)
        elapsed = time.perf_counter() - start

        score = result["score"]

        # Default binary classification
        binary_prediction = (
            "AI-generated" if score >= 0.5 else "Real"
        )

        # Existing selective classification
        selective_prediction = result["prediction"]

        results.append({
            "image": image_path.name,
            "ground_truth": ground_truth,
            "score": score,
            "binary_prediction": binary_prediction,
            "selective_prediction": selective_prediction,
            "time": elapsed
        })

        print(
            f"{image_path.name:<10} "
            f"Ground truth: {ground_truth:<13} | "
            f"Score: {score:.6f} | "
            f"Binary: {binary_prediction:<13} | "
            f"Selective: {selective_prediction:<13}"
        )

    except Exception as error:
        failed_images.append(image_path.name)

        print(
            f"{image_path.name}: Ground truth: {ground_truth} | ERROR - {error}"
        )


# --------------------------------------------------
# 5. Prediction summary
# --------------------------------------------------

print("\n--- Default Binary Prediction Summary ---")

for label in ["Real", "AI-generated"]:
    count = sum(
        item["binary_prediction"] == label
        for item in results
    )
    print(f"{label}: {count}")


print("\n--- Selective Prediction Summary ---")

for label in ["Real", "AI-generated", "Can't Say"]:
    count = sum(
        item["selective_prediction"] == label
        for item in results
    )
    print(f"{label}: {count}")


print("\n--- Incorrect Predictions vs Ground Truth ---")

evaluated_results = [
    item for item in results if item["ground_truth"] != "Unknown"
]
total = len(evaluated_results)
print(f"Evaluated: {total} out of {len(image_paths)} images")

for name, key in [
    ("Binary", "binary_prediction"),
    ("Selective", "selective_prediction"),
]:
    incorrect = [
        item for item in evaluated_results
        if item[key] != "Can't Say" and item[key] != item["ground_truth"]
    ]
    abstained = sum(item[key] == "Can't Say" for item in evaluated_results)
    correct = total - len(incorrect) - abstained

    print(f"\n{name}: {len(incorrect)} incorrect out of {total} evaluated images")
    print(f"Correct: {correct} | Abstained (Can't Say): {abstained}")
    for item in incorrect:
        print(
            f"  {item['image']}: ground truth = {item['ground_truth']}, "
            f"predicted = {item[key]}"
        )

if failed_images:
    print(f"\nFailed (excluded): {len(failed_images)} — {', '.join(failed_images)}")
unknown_images = [item["image"] for item in results if item["ground_truth"] == "Unknown"]
if unknown_images:
    print(f"Unknown ground truth (excluded): {len(unknown_images)} — {', '.join(unknown_images)}")
