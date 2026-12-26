"""Turn images into rows of numbers for the classical models."""
import numpy as np
from skimage.feature import hog


def hog_features(images):
    """Edge directions in each part of the image: 324 numbers per image."""
    return np.array([hog(image, orientations=9, pixels_per_cell=(7, 7), cells_per_block=(2, 2)) for image in images],
                    dtype="float32")


def make_features(images, use_hog=True):
    """784 pixel values, plus 324 HOG values if use_hog is True."""
    pixels = images.reshape(len(images), -1)
    return np.hstack([pixels, hog_features(images)]) if use_hog else pixels
