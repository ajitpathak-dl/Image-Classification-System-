"""Load Fashion-MNIST and split it into training, validation and test sets."""
import tensorflow as tf
from sklearn.model_selection import train_test_split


def load_data(seed=42):
    """Return {"train": (images, labels), "val": ..., "test": ...} with pixels between 0 and 1.

    The 60,000 training images are split into 50,000 for training and 10,000 for validation.
    "stratify" keeps every class equally common in both parts.
    """
    (images, labels), (test_images, test_labels) = tf.keras.datasets.fashion_mnist.load_data()
    images, test_images = images.astype("float32") / 255, test_images.astype("float32") / 255
    train_images, val_images, train_labels, val_labels = train_test_split(
        images, labels, test_size=10_000, stratify=labels, random_state=seed)
    return {"train": (train_images, train_labels), "val": (val_images, val_labels), "test": (test_images, test_labels)}
