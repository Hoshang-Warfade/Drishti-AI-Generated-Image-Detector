from io import BytesIO
from pathlib import Path

from PIL import Image

from backend.app.inference import ImageDetector
from backend.app.exceptions import InvalidImageError


artifact_dir = Path(__file__).resolve().parents[1] / "artifacts"

detector = ImageDetector(artifact_dir)

def create_animated_image():
    buffer = BytesIO()

    first_frame = Image.new("RGB", (100, 100), "red")
    second_frame = Image.new("RGB", (100, 100), "blue")

    first_frame.save(
        buffer,
        format="WEBP",
        save_all=True,
        append_images=[second_frame],
        duration=100,
        loop=0
    )

    return buffer.getvalue()


def create_image_bytes(image_format, size=(100, 100)):
    buffer = BytesIO()
    Image.new("RGB", size).save(buffer, format=image_format)
    return buffer.getvalue()


test_cases = {
    "Empty file": b"",
    "Invalid image": b"This is not an image",
    "Oversized file": b"x" * (10 * 1024 * 1024 + 1),
    "Unsupported format": create_image_bytes("BMP"),
    "Excessive resolution": create_image_bytes("PNG", (6000, 5000)),
    "Animated image": create_animated_image(),
    "Corrupted image": create_image_bytes("PNG")[:40],
}


for name, image_bytes in test_cases.items():
    try:
        detector.predict(image_bytes)
    except InvalidImageError as exc:
        print(f"PASSED: {name} - {exc}")
    else:
        raise AssertionError(f"FAILED: {name}")

print("All validation tests passed.")