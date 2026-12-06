import json
from pathlib import Path
from io import BytesIO

import numpy as np
import tensorflow as tf
import keras
import keras_hub
from PIL import Image, UnidentifiedImageError
from .exceptions import InvalidImageError, InferenceError

MAX_FILE_SIZE = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
SUPPORTED_FORMATS = ("JPEG", "PNG", "WEBP")


class ImageDetector:

    def __init__(self, artifact_dir: str | Path):
        self.artifact_dir = Path(artifact_dir)

        self.config = json.loads(
            (self.artifact_dir / "inference_config.json").read_text()
        )

        converter_config = json.loads(
            (self.artifact_dir / "clip_converter_config.json").read_text()
        )

        self.converter = keras_hub.layers.CLIPImageConverter.from_config(
            converter_config
        )

        self.backbone = keras_hub.models.CLIPBackbone.from_preset(
            self.config["clip_preset"]
        )

        self.classifier = keras.models.load_model(
            self.artifact_dir / "experiment_d_best.keras",
            compile=False,
            safe_mode=True
        )

        self.threshold = self.config["threshold"]
        self.labels = self.config["labels"]


    def _preprocess_image(self, image_bytes: bytes):
        if not image_bytes:
            raise InvalidImageError("Image file is empty.")

        if len(image_bytes) > MAX_FILE_SIZE:
            raise InvalidImageError("Image exceeds the maximum file size.")

        try:
            with Image.open(
                    BytesIO(image_bytes),
                    formats=SUPPORTED_FORMATS
            ) as image:

                if image.format not in SUPPORTED_FORMATS:
                    raise InvalidImageError("Unsupported image format.")

                if image.width * image.height > MAX_IMAGE_PIXELS:
                    raise InvalidImageError("Image resolution is too large.")

                if getattr(image, "n_frames", 1) != 1:
                    raise InvalidImageError("Animated images are not supported.")

                image = image.convert("RGB")

                buffer = BytesIO()

                image.save(
                    buffer,
                    format="JPEG",
                    quality=self.config["jpeg_quality"],
                    subsampling=self.config["jpeg_subsampling"],
                    optimize=self.config["jpeg_optimize"],
                    progressive=self.config["jpeg_progressive"]
                )

        except UnidentifiedImageError as exc:
            raise InvalidImageError(
                "Unsupported or invalid image format."
            ) from exc

        except (OSError, Image.DecompressionBombError) as exc:
            raise InvalidImageError(
                "Invalid or corrupted image."
            ) from exc

        decoded = tf.io.decode_jpeg(buffer.getvalue(), channels=3)

        decoded = tf.cast(decoded, tf.float32)

        return self.converter(tf.expand_dims(decoded, axis=0))



    def _extract_embedding(self, image_bytes: bytes) -> np.ndarray:
        processed = self._preprocess_image(image_bytes)

        embedding = self.backbone.get_vision_embeddings(processed)

        embedding = np.asarray(embedding, dtype=np.float32)

        if not np.isfinite(embedding).all():
            raise InferenceError("Invalid embedding values.")

        return embedding

    def predict(self, image_bytes: bytes) -> dict:
        embedding = self._extract_embedding(image_bytes)

        score = float(
            np.asarray(
                self.classifier(embedding, training=False)
            ).reshape(-1)[0]
        )

        if not np.isfinite(score) or not 0.0 <= score <= 1.0:
            raise InferenceError("Invalid prediction score.")

        class_id = int(score >= self.threshold)
        label = self.labels[str(class_id)]

        return {
            "label": label,
            "ai_score": score
        }