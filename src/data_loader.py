
import tensorflow as tf
import numpy as np

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]


def load_dataset():
    (x_train, y_train), (x_test, y_test) = (
        tf.keras.datasets.cifar10.load_data()
    )

    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    y_train = y_train.flatten()
    y_test = y_test.flatten()

    x_val = x_train[-5000:]
    y_val = y_train[-5000:]

    x_train = x_train[:-5000]
    y_train = y_train[:-5000]

    return (x_train, y_train), (x_val, y_val), (x_test, y_test)
