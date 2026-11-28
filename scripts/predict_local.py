import sys
from pathlib import Path

from artifacts.preprocessing_reference import (
    load_components,
    predict_image
)

backbone, converter, classifier = load_components()

for path in sys.argv[1:]:
    image_path = Path(path)

    result = predict_image(
        image_path.read_bytes(),
        backbone,
        converter,
        classifier
    )

    print("\nImage:", image_path.name)
    print("Prediction:", result["label"])
    print("AI score:", result["ai_score"])