import json
import pickle
import numpy as np
import tensorflow as tf

from tensorflow.keras.preprocessing.sequence import pad_sequences
from src.cleaning import clean_text


# Load saved model
model = tf.keras.models.load_model("notebooks/models/lstm_best.keras")

# Load tokenizer
with open("notebooks/models/tokenizer.pkl", "rb") as file:
    tokenizer = pickle.load(file)

# Load configuration
with open("notebooks/models/config.json", "r") as file:
    config = json.load(file)

MAX_SEQUENCE_LENGTH = config["max_sequence_length"]

EMOTION_MAPPING = {
    int(key): value
    for key, value in config["emotion_mapping"].items()
}


def predict(text):
    # Handle invalid inputs
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Input must be a non-empty string.")

    # Clean the input
    cleaned_text = clean_text(text)

    # Convert text into a sequence
    sequence = tokenizer.texts_to_sequences([cleaned_text])

    # Apply padding
    padded_sequence = pad_sequences(
        sequence,
        maxlen=MAX_SEQUENCE_LENGTH,
        padding="post",
        truncating="post"
    )

    # Predict probabilities
    probabilities = model.predict(padded_sequence, verbose=0)[0]

    # Get predicted emotion
    predicted_index = int(np.argmax(probabilities))

    return {
        "emotion": EMOTION_MAPPING[predicted_index],
        "probabilities": {
            EMOTION_MAPPING[i]: float(probabilities[i])
            for i in range(6)
        }
    }