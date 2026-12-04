
import numpy as np

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical
from sklearn.utils.class_weight import compute_class_weight


def prepare_data(
    train_texts,
    val_texts,
    test_texts,
    train_labels,
    val_labels,
    test_labels,
    max_sequence_length,
    max_words=10000,
    num_classes=6
):
    # 1. Build vocabulary using TRAIN only
    tokenizer = Tokenizer(
        num_words=max_words,
        oov_token="<OOV>"
    )
    tokenizer.fit_on_texts(train_texts)

    # 2. Convert texts into sequences
    train_sequences = tokenizer.texts_to_sequences(train_texts)
    val_sequences = tokenizer.texts_to_sequences(val_texts)
    test_sequences = tokenizer.texts_to_sequences(test_texts)

    # 3. Apply padding
    X_train = pad_sequences(
        train_sequences,
        maxlen=max_sequence_length,
        padding="post",
        truncating="post"
    )

    X_val = pad_sequences(
        val_sequences,
        maxlen=max_sequence_length,
        padding="post",
        truncating="post"
    )

    X_test = pad_sequences(
        test_sequences,
        maxlen=max_sequence_length,
        padding="post",
        truncating="post"
    )

    # 4. One-hot encode labels
    y_train = to_categorical(train_labels, num_classes)
    y_val = to_categorical(val_labels, num_classes)
    y_test = to_categorical(test_labels, num_classes)

    # 5. Calculate class weights using TRAIN only
    classes = np.unique(train_labels)

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=train_labels
    )

    class_weights = dict(zip(classes, weights))

    return (
        tokenizer,
        X_train, X_val, X_test,
        y_train, y_val, y_test,
        class_weights
    )
