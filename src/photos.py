"""Get the real clothing photos (a free dataset with 3,781 photos, already split into three parts)."""
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from src.classes import PHOTO_CLASSES

URL = "https://github.com/alexeygrigorev/clothing-dataset-small/archive/refs/heads/master.zip"
DATA = Path(__file__).parent.parent / "data"
FOLDERS = list(PHOTO_CLASSES)


def find_photos():
    """Download the photos once, and return the folder that holds train, validation and test."""
    if not DATA.exists():
        print("Downloading the clothing photos (about 100 MB). This can take a few minutes.", flush=True)
        unfinished = DATA.with_name("data_unfinished")
        shutil.rmtree(unfinished, ignore_errors=True)
        with tempfile.TemporaryFile() as file:
            with urllib.request.urlopen(URL) as reply:
                shutil.copyfileobj(reply, file)
            zipfile.ZipFile(file).extractall(unfinished)
        shutil.move(unfinished, DATA)
    return next(path.parent for path in DATA.rglob("train") if path.is_dir())


def list_photos(part):
    """Return the files and the labels of one part: "train", "validation" or "test"."""
    folder = find_photos() / part
    paths = sorted(path for name in FOLDERS for path in (folder / name).iterdir())
    return paths, np.array([FOLDERS.index(path.parent.name) for path in paths])
