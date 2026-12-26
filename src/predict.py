"""Classify one photo. The models are stored in the ONNX format, so this file does not need TensorFlow."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime
from PIL import Image, ImageOps

from src.classes import CLASSES, PHOTO_CLASSES

MODELS = Path(__file__).parent.parent / "models"
PHOTO_SIZE = 224
SURE = 0.7                                                         # below this, the demo says that it is not sure


@lru_cache
def load_model(name):
    return onnxruntime.InferenceSession(MODELS / name, providers=["CPUExecutionProvider"])


def rank(names, probabilities):
    """Return [(name, probability), ...] with the most likely name first."""
    return [(names[i], float(probabilities[i])) for i in np.argsort(probabilities)[::-1]]


# --- the photo model: MobileNetV2 fine-tuned on real photos --------------------------------------

def make_upright(photo):
    """Turn a phone photo the right way up, and put a cut-out item on a white background."""
    photo = ImageOps.exif_transpose(photo)
    if photo.has_transparency_data:
        photo = photo.convert("RGBA")
        photo = Image.alpha_composite(Image.new("RGBA", photo.size, "white"), photo)
    return photo.convert("RGB")


def prepare_photo(photo):
    """Make a photo 224 x 224 pixels, the size that the model expects. Also used for training."""
    return np.asarray(make_upright(photo).resize((PHOTO_SIZE, PHOTO_SIZE), Image.Resampling.BILINEAR))


def photo_probabilities(photo, looks=2):
    """Return the 10 probabilities for one photo.

    The model looks at the whole photo and then at its centre, and the two answers are averaged. The second look helps
    when the item is small in the photo.
    """
    photo = make_upright(photo)
    width, height = photo.size
    centre = photo.crop((width // 8, height // 8, width - width // 8, height - height // 8))
    views = np.stack([prepare_photo(photo), prepare_photo(centre)][:looks]).astype("float32")
    return load_model("photo_model.onnx").run(None, {"image": views})[0].mean(axis=0)


def predict(photo):
    return rank(list(PHOTO_CLASSES.values()), photo_probabilities(photo))


# --- the small CNN from part 1: trained on Fashion-MNIST -----------------------------------------

def prepare_small(photo):
    """Make a photo look like Fashion-MNIST: a light item on a black 28 x 28 background."""
    gray = np.asarray(ImageOps.exif_transpose(photo).convert("L"), dtype="float32") / 255
    border = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])
    if np.median(border) > 0.5:                                    # a light background, so invert the photo
        gray = 1 - gray
    gray = np.clip(gray - min(np.median(border), 1 - np.median(border)), 0, 1)       # make the background black

    rows, columns = np.where(gray > 0.1)
    if len(rows) == 0:                                             # an empty photo
        return np.zeros((28, 28), dtype="float32")
    item = gray[rows.min():rows.max() + 1, columns.min():columns.max() + 1]          # crop to the item

    scale = 28 / max(item.shape)                                   # the longer side becomes 28 pixels
    size = (max(1, round(item.shape[1] * scale)), max(1, round(item.shape[0] * scale)))
    item = item / item.max()                                       # full contrast, for dull photos
    small = np.asarray(Image.fromarray((item * 255).astype("uint8")).resize(size, Image.Resampling.LANCZOS)) / 255
    result = np.zeros((28, 28), dtype="float32")
    top, left = (28 - size[1]) // 2, (28 - size[0]) // 2
    result[top:top + size[1], left:left + size[0]] = small         # place it in the centre
    return result


def cnn_probabilities(images):
    """Take images of shape (n, 28, 28) and return the 10 probabilities for each one."""
    return load_model("cnn.onnx").run(None, {"image": np.asarray(images, dtype="float32")[..., None]})[0]


def predict_with_small_cnn(photo):
    return rank(CLASSES, cnn_probabilities([prepare_small(photo)])[0])
