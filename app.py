from flask import Flask, request, jsonify, render_template
from tensorflow.keras.models import load_model
from PIL import Image, UnidentifiedImageError
from pathlib import Path
import tensorflow as tf
import numpy as np

app = Flask(__name__, template_folder="page")

# Limit upload size to 5 MB
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024

# Load the trained CNN model
MODEL_PATH = Path(__file__).parent / "model" / "cat_dog_model.keras"
model = load_model(MODEL_PATH, compile=False)
model.compile(run_eagerly=True, jit_compile=False)

# Home page
@app.route("/")
def home():
    return render_template("index.html")


# Image classification endpoint
@app.route("/predict", methods=["POST"])
def predict():

    # Check if an image was submitted
    if "image" not in request.files:
        return jsonify({"error": "No image provided."}), 400

    file = request.files["image"]

    # Check if the file is empty
    if not file.filename:
        return jsonify({"error": "No file selected."}), 400

    try:

        # Open and validate the image
        with Image.open(file.stream) as image:

            # Check image format
            if image.format not in ["JPEG", "PNG"]:
                return jsonify({"error": "Unsupported image format."}), 400

            # Check image dimensions
            if image.width > 5000 or image.height > 5000:
                return jsonify({"error": "Image dimensions are too large."}), 400

            # Convert image to RGB
            image = image.convert("RGB")

            # Resize image to match model input
            image_array = tf.image.resize(
                np.array(image), (128, 128)
            ).numpy()

        # Normalize pixel values
        image_array = image_array / 255.0

        # Add batch dimension
        image_array = np.expand_dims(image_array, axis=0)

        # Generate prediction
        prediction = float(model.predict(image_array, verbose=0)[0][0])

        # Determine the classification
        if prediction > 0.5:
            label = "Dog"
            confidence = prediction
        else:
            label = "Cat"
            confidence = 1 - prediction

        # Return prediction as JSON
        return jsonify({
            "prediction": label,
            "confidence": round(confidence * 100, 2)
        })

    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        return jsonify({"error": "Invalid or corrupted image."}), 400

    except Exception:
        app.logger.exception("Image prediction failed.")
        return jsonify({"error": "Unable to process image."}), 500


# Handle oversized files
@app.errorhandler(413)
def file_too_large(error):
    return jsonify({"error": "Upload exceeds the 5 MB request limit."}), 413


# Start the Flask server
if __name__ == "__main__":
    app.run()