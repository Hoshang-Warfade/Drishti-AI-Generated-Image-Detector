from pathlib import Path
import json

import keras
import keras_hub
import tensorflow as tf



def decode_image(image_path):
    image_bytes = tf.io.read_file(str(image_path))

    image = tf.io.decode_image(
        image_bytes,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    return image


def preprocess_image(image, clip_converter):
    # Add the batch dimension
    image = tf.expand_dims(image, axis=0)

    # Apply CLIP's pretrained preprocessing
    image = clip_converter(image)

    return image


def predict_image(
    image_path,
    clip_backbone,
    clip_converter,
    classifier,
    policy
):
    # Decode and preprocess the image
    image = decode_image(image_path)
    processed_image = preprocess_image(image, clip_converter)

    # Extract 512-dimensional CLIP embedding
    embedding = clip_backbone.get_vision_embeddings(
        processed_image
    )

    # Run the C3 classifier
    score = float(
        classifier.predict(embedding, verbose=0)[0, 0]
    )

    # Apply the saved selective classification policy
    if score < policy["lower_threshold"]:
        prediction = "Real"
    elif score >= policy["upper_threshold"]:
        prediction = "AI-generated"
    else:
        prediction = "Can't Say"

    return {
        "prediction": prediction,
        "score": score
    }


class ImageDetector:

    def __init__(self):
        BASE_DIR = Path(__file__).resolve().parent

        MODEL_PATH = BASE_DIR / "models" / "c3_mlp_best.keras"
        POLICY_PATH = BASE_DIR / "models" / "c3_selective_policy.json"

        print("Loading CLIP backbone...")

        self.clip_backbone = keras_hub.models.CLIPBackbone.from_preset(
            "clip_vit_base_patch32",
            load_weights=True
        )

        self.clip_backbone.trainable = False

        self.clip_converter = keras_hub.layers.CLIPImageConverter.from_preset(
            "clip_vit_base_patch32"
        )

        print("Loading C3 classifier...")

        self.classifier = keras.models.load_model(
            MODEL_PATH,
            compile=False
        )

        with open(POLICY_PATH, "r", encoding="utf-8") as file:
            self.policy = json.load(file)

        print("ImageDetector initialized successfully!")

    def predict(self, image_path):
        return predict_image(
            image_path,
            self.clip_backbone,
            self.clip_converter,
            self.classifier,
            self.policy
        )