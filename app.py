
import gradio as gr
import tensorflow as tf
import numpy as np
from PIL import Image
import os

# Load trained CNN model
MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "pneumonia_cnn.keras"
)

model = tf.keras.models.load_model(MODEL_PATH)

# Image preprocessing
def predict_image(image):

    if image is None:
        return {"Please upload an image": 1.0}

    image = image.convert("L")
    image = image.resize((128, 128))

    image_array = np.array(
        image, dtype=np.float32
    ) / 255.0

    image_array = image_array.reshape(
        1, 128, 128, 1
    )

    # Prediction
    probability = float(
        model.predict(image_array, verbose=0)[0][0]
    )

    normal_probability = 1 - probability

    return {
        "Normal": normal_probability,
        "Pneumonia": probability
    }

# Build application
with gr.Blocks(title="Pneumonia Classification CNN") as demo:

    gr.Markdown(
        """
        # Human Disease Classification Using Customized CNN

        ### Pneumonia Classification Using Chest X-ray Images

        Upload a chest X-ray image to classify it as
        Normal or Pneumonia.
        """
    )

    image_input = gr.Image(
        type="pil",
        label="Upload Chest X-ray Image"
    )

    classify_button = gr.Button(
        "Classify Image",
        variant="primary"
    )

    output = gr.Label(
        num_top_classes=2,
        label="Prediction Probabilities"
    )

    clear_button = gr.ClearButton(
        [image_input, output],
        value="Reset / Clear"
    )

    gr.Markdown(
        """
        **Disclaimer:** This application is intended
        for academic and research purposes only.
        It is not a clinically validated medical
        diagnostic tool and must not be used for
        medical decisions.
        """
    )

    classify_button.click(
        fn=predict_image,
        inputs=image_input,
        outputs=output
    )

demo.launch(share=True)
