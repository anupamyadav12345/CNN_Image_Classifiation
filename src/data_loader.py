import tensorflow as tf
import numpy as np

# CIFAR-10 class names
CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]


def load_dataset():
    # Load CIFAR-10 dataset
    (x_train, y_train), (x_test, y_test) = (
        tf.keras.datasets.cifar10.load_data()
    )

    # Normalize images
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    # Flatten labels
    y_train = y_train.flatten()
    y_test = y_test.flatten()

    # Create training and validation datasets
    x_val = x_train[-5000:]
    y_val = y_train[-5000:]

    x_train = x_train[:-5000]
    y_train = y_train[:-5000]