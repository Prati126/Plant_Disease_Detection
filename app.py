import io
import json
import numpy as np
import tensorflow as tf
import streamlit as st
import matplotlib.pyplot as plt

from PIL import Image, UnidentifiedImageError


# ---------------- CONFIGURATION ----------------

st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌿",
    layout="wide"
)

MODEL_PATH = "models/plant_disease_model.keras"
CLASS_PATH = "models/class_names.json"
IMG_SIZE = (160, 160)


# ---------------- LOAD MODEL AND CLASSES ----------------

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


@st.cache_data
def load_classes():
    with open(CLASS_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


# ---------------- GRAD-CAM ----------------

def create_gradcam(model, img_array, predicted_index):
    """
    Create a Grad-CAM heatmap using the MobileNetV2 feature map
    and the trained classification head.
    """
    try:
        base_model = model.get_layer("mobilenetv2_1.00_160")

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

        with tf.GradientTape() as tape:
            conv_outputs, preds = grad_model(
                img_array,
                training=False
            )
            class_score = preds[:, predicted_index]

        grads = tape.gradient(class_score, conv_outputs)

        if grads is None:
            return None

        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_outputs = conv_outputs[0]

        heatmap = tf.reduce_sum(
            conv_outputs * pooled_grads,
            axis=-1
        )

        heatmap = tf.maximum(heatmap, 0)
        heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-8)

        return heatmap.numpy()

    except Exception as error:
        st.warning(f"Grad-CAM could not be generated: {error}")
        return None


# ---------------- DISEASE INFORMATION ----------------

def disease_information(class_name):
    name = class_name.replace("_", " ")

    if "healthy" in class_name.lower():
        return (
            "Healthy Leaf",
            "The model classified this leaf as healthy.",
            "Continue proper watering, provide suitable sunlight, "
            "and monitor the plant regularly."
        )

    prevention = (
        "Remove severely affected leaves when appropriate, avoid "
        "overhead watering, maintain good air circulation, and consult "
        "a local agricultural expert for suitable treatment."
    )

    return (
        name,
        "The model detected a possible plant disease.",
        prevention
    )


# ---------------- MAIN APPLICATION ----------------

st.title("🌿 Automated Plant Disease Detection")

st.write(
    "Deep Learning Based Plant Leaf Disease Classification "
    "Using MobileNetV2"
)

st.divider()


# Load model and class names
try:
    model = load_model()
    class_names = load_classes()

    if not isinstance(class_names, list):
        raise ValueError(
            "class_names.json must contain a JSON list of class names."
        )

    if len(class_names) != model.output_shape[-1]:
        raise ValueError(
            "The number of class names does not match the model output."
        )

except Exception as error:
    st.error(f"Model or class-name loading failed: {error}")
    st.stop()

st.success("AI Model Loaded Successfully")


# Upload image
uploaded_file = st.file_uploader(
    "Upload a Plant Leaf Image",
    type=["jpg", "jpeg", "png"]
)


# ---------------- IMAGE DISPLAY AND PREDICTION ----------------

if uploaded_file is not None:
    try:
        image_bytes = uploaded_file.getvalue()

        if not image_bytes:
            st.error("The uploaded file is empty. Please upload another image.")
            st.stop()

        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        resized_image = image.resize(IMG_SIZE)

        # Prepare image for MobileNetV2
        img_array = np.asarray(resized_image, dtype=np.float32)
        img_array = np.expand_dims(img_array, axis=0)

        img_array = tf.keras.applications.mobilenet_v2.preprocess_input(
            img_array
        )

        # Display uploaded image and prediction in two columns
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Uploaded Leaf Image")

            fig_upload, ax_upload = plt.subplots(figsize=(6, 5))
            ax_upload.imshow(image)
            ax_upload.set_title("Uploaded Plant Leaf")
            ax_upload.axis("off")

            st.pyplot(fig_upload)
            plt.close(fig_upload)

        # Run prediction
        with st.spinner("Analyzing plant leaf..."):
            predictions = model.predict(img_array, verbose=0)[0]

        predicted_index = int(np.argmax(predictions))
        predicted_class = class_names[predicted_index]
        confidence = float(predictions[predicted_index]) * 100

        with col2:
            st.subheader("Prediction Result")
            st.metric(
                "Predicted Disease",
                predicted_class.replace("_", " ")
            )
            st.metric("Confidence", f"{confidence:.2f}%")
            st.progress(float(np.clip(confidence / 100, 0.0, 1.0)))

        st.caption(
            "Confidence is the model's prediction score, not a guarantee "
            "of a confirmed diagnosis."
        )

        st.divider()

        # Top 3 predictions
        st.subheader("Top 3 Predictions")

        top_indices = np.argsort(predictions)[-3:][::-1]

        for index in top_indices:
            st.write(f"**{class_names[index].replace('_', ' ')}**")
            st.progress(
                float(np.clip(predictions[index], 0.0, 1.0))
            )
            st.caption(f"{predictions[index] * 100:.2f}%")

        st.divider()

        # Disease information
        st.subheader("Disease Information")

        title, description, prevention = disease_information(
            predicted_class
        )

        st.write(f"**{title}**")
        st.write(description)
        st.write("**General Prevention Guidance:**")
        st.write(prevention)

        st.divider()

        # Grad-CAM visualization
        st.subheader("Grad-CAM Explainability")

        with st.spinner("Generating Grad-CAM heatmap..."):
            heatmap = create_gradcam(
                model,
                img_array,
                predicted_index
            )

        if heatmap is not None:
            fig_gradcam, ax_gradcam = plt.subplots(figsize=(7, 5))

            ax_gradcam.imshow(
                resized_image,
                interpolation="nearest"
            )
            ax_gradcam.imshow(
                heatmap,
                cmap="jet",
                alpha=0.45,
                interpolation="bilinear"
            )

            ax_gradcam.set_title("Grad-CAM Heatmap")
            ax_gradcam.axis("off")

            st.pyplot(fig_gradcam)
            plt.close(fig_gradcam)

        else:
            st.warning(
                "Grad-CAM visualization is unavailable for this prediction."
            )

    except UnidentifiedImageError:
        st.error(
            "The uploaded file is not a valid image. "
            "Please upload a JPG, JPEG, or PNG image."
        )

    except Exception as error:
        st.error(f"Image processing or prediction failed: {error}")


# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "Academic Project | Plant Disease Detection Using Deep Learning"
)
