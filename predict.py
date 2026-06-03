import argparse
import os
import numpy as np
from PIL import Image
import tensorflow as tf

CLASS_NAMES = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative DR",
]


def load_and_preprocess_image(image_path, target_size=(224, 224)):
    image = Image.open(image_path).convert("RGB")
    image = image.resize(target_size)
    image_array = np.asarray(image, dtype=np.float32) / 255.0
    image_array = np.expand_dims(image_array, axis=0)
    return image_array


def predict_image(model_path, image_path):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file not found: {image_path}")

    model = tf.keras.models.load_model(model_path)
    image_tensor = load_and_preprocess_image(image_path)
    predictions = model.predict(image_tensor)

    if predictions.shape[-1] == 1:
        probability = float(predictions[0][0])
        label = "Positive" if probability >= 0.5 else "Negative"
        return label, probability

    predicted_index = int(np.argmax(predictions[0]))
    probability = float(np.max(predictions[0]))
    label = CLASS_NAMES[predicted_index] if predicted_index < len(CLASS_NAMES) else str(predicted_index)
    return label, probability


def parse_args():
    parser = argparse.ArgumentParser(description="Predict diabetic retinopathy from an input image.")
    parser.add_argument("--image", required=True, help="Path to the input image.")
    parser.add_argument("--model", default="model.h5", help="Path to the trained Keras model file.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    label, confidence = predict_image(args.model, args.image)
    print(f"Prediction: {label}")
    print(f"Confidence: {confidence:.4f}")
