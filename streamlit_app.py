
import streamlit as st
import tensorflow as tf
import numpy as np

from PIL import Image
from pathlib import Path


# Application configuration
st.set_page_config(
    page_title="Pneumonia Detection",
    page_icon="🫁",
    layout="centered"
)

st.title("Chest X-Ray Pneumonia Detection")

st.write(
    "Upload a chest X-ray image to classify it as "
    "NORMAL or PNEUMONIA."
)

st.warning(
    "This application is an educational machine learning "
    "demonstration and is not a medical diagnostic tool."
)


# Load the trained model once
@st.cache_resource
def load_model():
    model_path = Path(__file__).parent / "model.keras"
    return tf.keras.models.load_model(model_path)


model = load_model()


# Image upload
uploaded_file = st.file_uploader(
    "Upload a chest X-ray image",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("L")

    st.image(
        image,
        caption="Uploaded chest X-ray",
        width=350
    )

    if st.button("Classify image"):

        # Preprocess image
        image = image.resize((128, 128))

        image_array = np.asarray(
            image,
            dtype=np.float32
        )

        image_array = np.expand_dims(
            image_array,
            axis=(0, -1)
        )

        # Model prediction
        prediction = float(
            model.predict(image_array, verbose=0)[0][0]
        )

        # Interpret prediction
        if prediction >= 0.5:
            predicted_class = "PNEUMONIA"
            confidence = prediction
        else:
            predicted_class = "NORMAL"
            confidence = 1 - prediction

        st.subheader("Prediction result")

        st.success(f"Predicted class: {predicted_class}")

        st.metric(
            "Model confidence",
            f"{confidence * 100:.2f}%"
        )

        st.write(
            f"Probability of NORMAL: {(1 - prediction) * 100:.2f}%"
        )

        st.write(
            f"Probability of PNEUMONIA: {prediction * 100:.2f}%"
        )
