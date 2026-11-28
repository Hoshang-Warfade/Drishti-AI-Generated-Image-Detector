import tensorflow as tf
import keras_hub

print("Loading CLIP backbone...")

clip_backbone = keras_hub.models.CLIPBackbone.from_preset(
    "clip_vit_base_patch32",
    load_weights=True
)

clip_backbone.trainable = False

print("CLIP backbone loaded successfully!")

clip_converter = keras_hub.layers.CLIPImageConverter.from_preset(
    "clip_vit_base_patch32"
)

print("CLIP image converter loaded successfully!")


# Create a synthetic RGB image for testing
dummy_image = tf.random.uniform(
    shape=(1, 256, 256, 3),
    minval=0,
    maxval=256,
    dtype=tf.int32
)

# Preprocess using the original CLIP converter
processed_image = clip_converter(dummy_image)

print("Preprocessed shape:", processed_image.shape)

# Extract CLIP image embeddings
embeddings = clip_backbone.get_vision_embeddings(
    processed_image
)

print("Embedding shape:", embeddings.shape)