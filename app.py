
import os
from pathlib import Path

import gradio as gr
import numpy as np
import tensorflow as tf

from PIL import Image


# --------------------------------------------------
# Configuration
# --------------------------------------------------

IMAGE_SIZE = (128, 128)
MODEL_PATH = Path(__file__).parent / "model.keras"


# --------------------------------------------------
# Load trained CNN model
# --------------------------------------------------

model = tf.keras.models.load_model(MODEL_PATH)


# --------------------------------------------------
# Image classification
# --------------------------------------------------

def classify_image(image):

    if image is None:
        return None

    # Convert image to grayscale
    image = image.convert("L")

    # Resize to match model input
    image = image.resize(IMAGE_SIZE)

    # Convert to NumPy array
    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    # Add batch and channel dimensions
    image_array = np.expand_dims(
        image_array,
        axis=(0, -1)
    )

    # Model prediction
    prediction = float(
        model.predict(image_array, verbose=0)[0][0]
    )

    # Calculate class probabilities
    normal_probability = 1.0 - prediction
    pneumonia_probability = prediction

    return {
        "NORMAL": normal_probability,
        "PNEUMONIA": pneumonia_probability
    }


# --------------------------------------------------
# Gradio interface
# --------------------------------------------------

with gr.Blocks(title="Pneumonia Detection CNN") as demo:

    gr.Markdown(
        """
        # Chest X-Ray Pneumonia Detection

        Upload a chest X-ray image to classify it as
        **NORMAL** or **PNEUMONIA**.

        This application uses a custom-trained
        Convolutional Neural Network (CNN).

        **Disclaimer:** This is an educational machine
        learning project, not a medical diagnostic tool.
        """
    )

    with gr.Row():

        image_input = gr.Image(
            label="Upload Chest X-Ray",
            type="pil"
        )

        result = gr.Label(
            label="Classification Results",
            num_top_classes=2
        )

    classify_button = gr.Button(
        "Classify Image",
        variant="primary"
    )

    classify_button.click(
        fn=classify_image,
        inputs=image_input,
        outputs=result
    )

    gr.ClearButton(
        [image_input, result],
        value="Clear"
    )


# --------------------------------------------------
# Start server (Render deployment)
# --------------------------------------------------

if __name__ == "__main__":

    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860)),
        share=False
    )
