
import gradio as gr
import tensorflow as tf
import numpy as np

from PIL import Image
from pathlib import Path


MODEL_PATH = Path(__file__).parent / "model.keras"

IMG_SIZE = 128

# Load the trained CNN
model = tf.keras.models.load_model(MODEL_PATH)


def predict_image(image):

    if image is None:
        raise gr.Error("Please upload a chest X-ray image.")

    # Convert to grayscale
    image = image.convert("L")

    # Resize
    image = image.resize((IMG_SIZE, IMG_SIZE))

    # Convert to NumPy array
    image_array = np.array(
        image,
        dtype=np.float32
    )

    # Add channel and batch dimensions
    image_array = np.expand_dims(
        image_array,
        axis=-1
    )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    # Model prediction
    pneumonia_probability = float(
        model.predict(image_array, verbose=0)[0][0]
    )

    normal_probability = 1.0 - pneumonia_probability

    # Return class-wise probabilities
    probabilities = {
        "Normal": normal_probability,
        "Pneumonia": pneumonia_probability
    }

    return probabilities


with gr.Blocks(
    title="Pneumonia Classification CNN"
) as demo:

    gr.Markdown(
        """
        # Pneumonia Classification Using CNN

        Upload a chest X-ray image to obtain a
        model-generated classification.

        **Classes:** Normal and Pneumonia
        """
    )

    with gr.Row():

        image_input = gr.Image(
            label="Upload Chest X-ray",
            type="pil",
            sources=["upload"]
        )

        prediction_output = gr.Label(
            label="Classification Results",
            num_top_classes=2
        )

    classify_button = gr.Button(
        "Classify Image",
        variant="primary"
    )

    reset_button = gr.ClearButton(
        value="Reset / Clear",
        components=[
            image_input,
            prediction_output
        ]
    )

    classify_button.click(
        fn=predict_image,
        inputs=image_input,
        outputs=prediction_output
    )

    gr.Markdown(
        """
        ---

        ### Medical Use Disclaimer

        This application is developed exclusively
        for academic learning and research.

        It is not clinically validated and must not
        be used as a medical diagnostic tool.

        Do not upload identifiable or private
        patient information.
        """
    )


if __name__ == "__main__":

    demo.launch(
        server_name="0.0.0.0",
        server_port=7860
    )
