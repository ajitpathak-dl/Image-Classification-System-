"""Tests for the demo. They do not need TensorFlow.  Run with:  python -m pytest"""
import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.classes import CLASSES, PHOTO_CLASSES
from src.predict import cnn_probabilities, predict, predict_with_small_cnn, prepare_photo, prepare_small

ROOT = Path(__file__).parent.parent
SAMPLES = sorted((ROOT / "sample").glob("*.jpg"))
PHOTOS = [path for path in SAMPLES if path.stem != "hard_example"]          # the model gets the hard example wrong
SMALL_IMAGES = sorted((ROOT / "tests" / "fashion_mnist").glob("*.png"))


# --- the photo model -----------------------------------------------------------------------------

@pytest.mark.parametrize("path", PHOTOS, ids=lambda path: path.stem)
def test_sample_photos(path):
    ranking = predict(Image.open(path))
    assert ranking[0][0].lower() == path.stem.replace("_", " ")
    assert {name for name, _ in ranking} == set(PHOTO_CLASSES.values())
    assert sum(probability for _, probability in ranking) == pytest.approx(1, abs=1e-4)


def test_sideways_phone_photo_is_turned_upright():
    upright, note, file = Image.open(PHOTOS[0]).convert("RGB"), Image.Exif(), io.BytesIO()
    note[0x0112] = 6                                             # phones save a sideways photo with this note
    upright.rotate(90, expand=True).save(file, "PNG", exif=note)
    assert np.array_equal(prepare_photo(Image.open(file)), prepare_photo(upright))


def test_transparent_background_becomes_white():
    assert (prepare_photo(Image.new("RGBA", (50, 80), (0, 0, 0, 0))) == 255).all()


@pytest.mark.parametrize("mode", ["L", "P", "RGBA", "CMYK"])
def test_other_kinds_of_image_do_not_crash(mode):
    assert len(predict(Image.open(PHOTOS[0]).convert(mode))) == 10


# --- the small CNN -------------------------------------------------------------------------------

@pytest.mark.parametrize("path", SMALL_IMAGES, ids=lambda path: path.stem)
def test_small_cnn_on_fashion_mnist_images(path):
    ranking = predict_with_small_cnn(Image.open(path))
    assert ranking[0][0].lower() == path.stem.replace("_", " ")
    assert {name for name, _ in ranking} == set(CLASSES)


def test_small_cnn_gives_ten_probabilities_that_add_up_to_one():
    probabilities = cnn_probabilities(np.zeros((2, 28, 28)))
    assert probabilities.shape == (2, 10)
    assert np.allclose(probabilities.sum(axis=1), 1, atol=1e-5)


def test_photo_on_a_white_background_is_inverted_and_centred():
    photo = np.full((200, 100), 255, dtype="uint8")
    photo[60:140, 20:40] = 0                                    # a dark, tall item that is off centre
    image = prepare_small(Image.fromarray(photo))
    assert image.shape == (28, 28) and image[0, 0] == 0          # the background is now black
    rows, columns = np.where(image > 0.5)
    assert rows.max() - rows.min() == 27                         # the longer side fills the image
    assert abs((columns.min() + columns.max()) / 2 - 13.5) <= 1  # it is in the centre


def test_empty_photo_does_not_crash():
    assert prepare_small(Image.new("RGB", (50, 50), "white")).sum() == 0


# --- the page ------------------------------------------------------------------------------------

def open_page(sample):
    AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
    page = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not page.exception and not page.header                # nothing is shown before a photo is chosen
    page.selectbox[0].select_index([path.stem for path in SAMPLES].index(sample)).run()
    assert not page.exception
    return page


def test_page_shows_the_answer():
    page = open_page("t-shirt")
    assert page.header[0].value.startswith("T-shirt")
    assert not page.warning


def test_page_says_when_the_model_is_not_sure():
    assert "not sure" in open_page("hard_example").warning[0].value
