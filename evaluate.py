import os
import shutil
import json
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

MODEL_PATH = "models/plant_disease_model.keras"
OUTPUT_DIR = "outputs"
IMG_SIZE = (160, 160)
BATCH_SIZE = 16

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)

# Load class names
with open("models/class_names.json", "r") as f:
    class_names = json.load(f)

# Load the exact validation split used during training
with open("outputs/validation_files.json", "r") as f:
    validation_data = json.load(f)

file_paths = validation_data["files"]
y_true = np.array(validation_data["labels"])

print("Validation images:", len(file_paths))
print("Classes:", len(class_names))

def load_image(path):
    image = tf.io.read_file(path)
    image = tf.io.decode_image(
        image, channels=3, expand_animations=False
    )
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, IMG_SIZE)
    image = tf.keras.applications.mobilenet_v2.preprocess_input(image)
    return image

dataset = tf.data.Dataset.from_tensor_slices(file_paths)

dataset = dataset.map(
    load_image,
    num_parallel_calls=tf.data.AUTOTUNE
).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

print("Generating predictions...")
probabilities = model.predict(dataset)
y_pred = np.argmax(probabilities, axis=1)
# Save Misclassified Images
MISCLASSIFIED_DIR = os.path.join(
    OUTPUT_DIR, "misclassified_images"
)
os.makedirs(MISCLASSIFIED_DIR, exist_ok=True)

misclassified_count = 0

for i, (true_label, predicted_label) in enumerate(
    zip(y_true, y_pred)
):
    if true_label != predicted_label:
        source_path = file_paths[i]

        if os.path.isfile(source_path):
            original_name = os.path.basename(source_path)

            new_name = (
                f"{misclassified_count + 1:04d}_"
                f"Actual_{class_names[true_label]}_"
                f"Predicted_{class_names[predicted_label]}_"
                f"{original_name}"
            )

            destination = os.path.join(
                MISCLASSIFIED_DIR, new_name
            )

            shutil.copy2(source_path, destination)
            misclassified_count += 1

print("\nMisclassified Images:", misclassified_count)
print("Saved in:", MISCLASSIFIED_DIR)

accuracy = accuracy_score(y_true, y_pred)

print("\nFinal Validation Accuracy:", round(accuracy * 100, 2), "%")

# Classification Report
report = classification_report(
    y_true,
    y_pred,
    labels=list(range(len(class_names))),
    target_names=class_names,
    digits=4,
    zero_division=0
)

print("\nCLASSIFICATION REPORT\n")
print(report)

with open(
    os.path.join(OUTPUT_DIR, "classification_report.txt"), "w"
) as f:
    f.write(report)

# Confusion Matrix
cm = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(len(class_names)))
)

plt.figure(figsize=(16, 13))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title("Plant Disease Detection - Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.xticks(rotation=90)
plt.yticks(rotation=0)
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "confusion_matrix.png"),
    dpi=300
)
plt.close()

print("\nEVALUATION COMPLETED SUCCESSFULLY!")
print("Results saved in outputs folder.")