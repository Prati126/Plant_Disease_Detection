import os
import json
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from PIL import Image

MODEL_PATH = "models/plant_disease_model.keras"
CLASS_PATH = "models/class_names.json"
OUTPUT_DIR = "outputs"

IMG_SIZE = (160, 160)

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Loading model...")

model = tf.keras.models.load_model(MODEL_PATH)

with open(CLASS_PATH, "r") as f:
    class_names = json.load(f)

# Get MobileNetV2 backbone
base_model = model.get_layer("mobilenetv2_1.00_160")

# Build a feature extractor using the backbone's own input
feature_extractor = tf.keras.Model(
    inputs=base_model.input,
    outputs=base_model.get_layer("out_relu").output
)

# Rebuild the prediction head for Grad-CAM
# This keeps features and predictions in the same graph
grad_input = tf.keras.Input(shape=(160, 160, 3))

x = model.get_layer("sequential")(grad_input)
features = base_model(x, training=False)

x = model.get_layer("global_average_pooling2d")(features)
x = model.get_layer("dropout")(x, training=False)
predictions = model.get_layer("dense")(x)

grad_model = tf.keras.Model(
    inputs=grad_input,
    outputs=[features, predictions]
)


def generate_gradcam(image_path):

    image = Image.open(image_path).convert("RGB")
    image = image.resize(IMG_SIZE)

    original = np.array(image)

    img_array = np.expand_dims(
        original.astype("float32"), axis=0
    )

    img_array = tf.keras.applications.mobilenet_v2.preprocess_input(
        img_array
    )

    with tf.GradientTape() as tape:

        conv_outputs, predictions = grad_model(
            img_array, training=False
        )

        predicted_index = tf.argmax(predictions[0])
        loss = predictions[:, predicted_index]

    grads = tape.gradient(loss, conv_outputs)

    if grads is None:
        print("Gradients could not be calculated.")
        return

    pooled_grads = tf.reduce_mean(
        grads, axis=(0, 1, 2)
    )

    conv_outputs = conv_outputs[0]

    heatmap = tf.reduce_sum(
        conv_outputs * pooled_grads,
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)

    heatmap = heatmap / (
        tf.reduce_max(heatmap) + 1e-8
    )

    heatmap = heatmap.numpy()

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.imshow(original)
    plt.title("Original Leaf Image")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(original)
    plt.imshow(
        heatmap,
        cmap="jet",
        alpha=0.45,
        extent=(0, IMG_SIZE[0], IMG_SIZE[1], 0)
    )
    plt.title("Grad-CAM Heatmap")
    plt.axis("off")

    plt.tight_layout()

    output_path = os.path.join(
        OUTPUT_DIR, "gradcam_result.png"
    )

    plt.savefig(output_path, dpi=200)
    plt.close()

    predicted_class = class_names[int(predicted_index)]

    confidence = (
        float(predictions[0][predicted_index]) * 100
    )

    print("Predicted Disease:", predicted_class)
    print("Confidence:", round(confidence, 2), "%")
    print("Grad-CAM saved:", output_path)


if __name__ == "__main__":

    test_folder = "data/PlantVillage"

    test_image = None

    for root, dirs, files in os.walk(test_folder):
        for file in files:
            if file.lower().endswith(
                (".jpg", ".jpeg", ".png")
            ):
                test_image = os.path.join(root, file)
                break

        if test_image:
            break

    if test_image:
        generate_gradcam(test_image)
    else:
        print("No test image found!")