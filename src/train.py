import os
import json
import pickle
import time
import numpy as np
import pandas as pd
import tensorflow as tf

from datasets import load_dataset
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Embedding, LSTM, Dense
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from sklearn.metrics import classification_report

from src.cleaning import clean_duplicates_and_missing, clean_text
from src.preprocessing import prepare_data


# Hyperparameters
MAX_WORDS = 10000
EMBEDDING_DIM = 64
RNN_UNITS = 64
NUM_CLASSES = 6
LEARNING_RATE = 0.001
EPOCHS = 10
BATCH_SIZE = 32

EMOTION_MAPPING = {
    0: "sadness", 1: "joy", 2: "love",
    3: "anger", 4: "fear", 5: "surprise"
}


def load_and_clean_data():
    dataset = load_dataset("dair-ai/emotion")

    train_df = pd.DataFrame(dataset["train"])
    val_df = pd.DataFrame(dataset["validation"])

    # Remove missing values, empty texts and duplicates
    train_df = clean_duplicates_and_missing(train_df, "TRAIN")
    val_df = clean_duplicates_and_missing(val_df, "VALIDATION")

    # Clean text
    train_df["text"] = train_df["text"].apply(clean_text)
    val_df["text"] = val_df["text"].apply(clean_text)

    return train_df, val_df


def prepare_training_data(train_df, val_df):
    lengths = train_df["text"].apply(lambda x: len(x.split()))
    max_sequence_length = int(np.ceil(np.percentile(lengths, 95)))

    return prepare_data(
        train_df["text"],
        val_df["text"],
        val_df["text"],  # Placeholder for the test-text argument
        train_df["label"],
        val_df["label"],
        val_df["label"],  # Placeholder for the test-label argument
        max_sequence_length=max_sequence_length,
        max_words=MAX_WORDS,
        num_classes=NUM_CLASSES
    ), max_sequence_length


def build_model(max_sequence_length):
    model = Sequential([
        Input(shape=(max_sequence_length,)),
        Embedding(MAX_WORDS, EMBEDDING_DIM),
        LSTM(RNN_UNITS),
        Dense(NUM_CLASSES, activation="softmax")
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


def train_model(model, X_train, y_train, X_val, y_val, class_weights):
    callbacks = [
        ModelCheckpoint(
            "models/best_lstm.keras",
            monitor="val_loss",
            save_best_only=True
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True
        )
    ]

    start_time = time.time()

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weights,
        callbacks=callbacks
    )

    print(f"Training time: {time.time() - start_time:.2f} seconds")
    return history


def evaluate_model(model, X_val, y_val):
    predictions = np.argmax(model.predict(X_val), axis=1)
    actual = np.argmax(y_val, axis=1)

    print(classification_report(
        actual,
        predictions,
        target_names=list(EMOTION_MAPPING.values())
    ))


def save_artifacts(model, tokenizer, max_sequence_length):
    os.makedirs("models", exist_ok=True)

    model.save("models/emotion_lstm.keras")

    with open("models/tokenizer.pkl", "wb") as file:
        pickle.dump(tokenizer, file)

    with open("models/config.json", "w") as file:
        json.dump({
            "max_sequence_length": max_sequence_length,
            "emotion_mapping": EMOTION_MAPPING
        }, file, indent=4)


def main():
    # Load and clean data
    train_df, val_df = load_and_clean_data()

    # Prepare sequences and labels
    data, max_sequence_length = prepare_training_data(train_df, val_df)

    (
        tokenizer, X_train, X_val, X_test,
        y_train, y_val, y_test, class_weights
    ) = data

    # Build and train LSTM
    model = build_model(max_sequence_length)
    model.summary()

    train_model(
        model, X_train, y_train,
        X_val, y_val, class_weights
    )

    # Evaluate on validation data
    evaluate_model(model, X_val, y_val)

    # Save model and preprocessing artifacts
    save_artifacts(model, tokenizer, max_sequence_length)


if __name__ == "__main__":
    main()