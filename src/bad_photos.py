"""How well does the photo model cope when a photo is not taken well? This does not need TensorFlow.

    python -m src.bad_photos

It changes the validation photos in different ways, and measures the accuracy again each time. It also compares one look
(the whole photo) with two looks (the whole photo and its centre).
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from src.photos import list_photos
from src.predict import make_upright, photo_probabilities

RESULTS = Path(__file__).parent.parent / "results"


def background(photo):
    """The typical colour along the edge of the photo."""
    pixels = np.asarray(photo)
    edge = np.concatenate([pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]])
    return tuple(int(value) for value in np.median(edge, axis=0))


def far_away(photo):
    """Add a wide border, so the old photo covers only 60% of the width and height."""
    bigger = Image.new("RGB", (int(photo.width / 0.6), int(photo.height / 0.6)), background(photo))
    bigger.paste(photo, ((bigger.width - photo.width) // 2, (bigger.height - photo.height) // 2))
    return bigger


CHANGES = {
    "As taken": lambda photo: photo,
    "Dark (half the light)": lambda photo: ImageEnhance.Brightness(photo).enhance(0.5),
    "Too bright (50% more light)": lambda photo: ImageEnhance.Brightness(photo).enhance(1.5),
    "Blurred": lambda photo: photo.filter(ImageFilter.GaussianBlur(3)),
    "Item far away": far_away,
    "Turned by 20 degrees": lambda photo: photo.rotate(20, Image.Resampling.BILINEAR, fillcolor=background(photo)),
    "Turned by 90 degrees": lambda photo: photo.rotate(90, expand=True),
}


def accuracy(photos, labels, looks):
    answers = np.array([photo_probabilities(photo, looks).argmax() for photo in photos])
    return float((answers == labels).mean())


def main():
    paths, labels = list_photos("validation")
    photos, results = [make_upright(Image.open(path)) for path in paths], {}
    print(f"{'Photo':30}{'One look':>10}{'Two looks':>11}")
    for name, change in CHANGES.items():
        changed = [change(photo) for photo in photos]
        one, two = accuracy(changed, labels, looks=1), accuracy(changed, labels, looks=2)
        results[name] = {"one_look": one, "two_looks": two}
        print(f"{name:30}{one:>10.1%}{two:>11.1%}", flush=True)
    (RESULTS / "bad_photos.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
