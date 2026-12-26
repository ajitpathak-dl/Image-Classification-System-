"""Teach a pretrained network to recognise real clothing photos (transfer learning).

    python -m src.train_photos

MobileNetV2 has already learned edges, textures and shapes from about 1.3 million photos (ImageNet). It is taught
clothing in two stages: first only a new final layer, then also the last part of the network, in small steps.
"""
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image
from tensorflow import keras
from tensorflow.keras import layers

from src.photos import FOLDERS, list_photos
from src.predict import MODELS, PHOTO_SIZE, prepare_photo

RESULTS = Path(__file__).parent.parent / "results"
SEED = 42


def load_part(part):
    paths, labels = list_photos(part)
    return np.stack([prepare_photo(Image.open(path)) for path in paths]), labels


def build_model(weights="imagenet"):
    base = keras.applications.MobileNetV2(include_top=False, weights=weights, input_shape=(PHOTO_SIZE, PHOTO_SIZE, 3))
    base.trainable = False
    change = keras.Sequential([                                    # random changes, used during training only
        layers.RandomFlip("horizontal", seed=SEED),
        layers.RandomRotation(0.08, seed=SEED),                    # up to 29 degrees
        layers.RandomZoom((-0.25, 0.25), (-0.25, 0.25), seed=SEED),          # closer, further away, wider or narrower
        layers.RandomBrightness(0.25, seed=SEED),
        layers.RandomContrast(0.25, seed=SEED)], name="random_changes")
    top = keras.Sequential([layers.GlobalAveragePooling2D(), layers.Dropout(0.3),
                            layers.Dense(len(FOLDERS), activation="softmax")], name="new_top")

    def connect(with_changes):
        image = keras.Input((PHOTO_SIZE, PHOTO_SIZE, 3), name="image")
        x = change(image) if with_changes else image
        x = layers.Rescaling(1 / 127.5, offset=-1)(x)              # MobileNetV2 expects values from -1 to 1
        return keras.Model(image, top(base(x, training=False)))

    return base, connect(True), connect(False)                     # the last two share the same weights


def fit(model, data, epochs, learning_rate):
    model.compile(keras.optimizers.Adam(learning_rate), "sparse_categorical_crossentropy", metrics=["accuracy"])
    history = model.fit(
        *data["train"], validation_data=data["validation"], epochs=epochs, batch_size=32, verbose=2,
        callbacks=[
            keras.callbacks.ReduceLROnPlateau("val_accuracy", factor=0.3, patience=2),       # smaller steps when stuck
            keras.callbacks.EarlyStopping("val_accuracy", patience=5, restore_best_weights=True),
        ])
    return [float(value) for value in history.history["val_accuracy"]]


def main():
    keras.utils.set_random_seed(SEED)
    data, start = {part: load_part(part) for part in ("train", "validation")}, time.time()
    base, training_model, model = build_model()

    print("Stage 1: teach only the new final layer")
    stage_1 = fit(training_model, data, epochs=8, learning_rate=1e-3)
    print("Stage 2: fine-tune the last part of the network")
    base.trainable = True
    for layer in base.layers[:base.layers.index(base.get_layer("block_12_expand"))]:
        layer.trainable = False
    stage_2 = fit(training_model, data, epochs=20, learning_rate=1e-4)

    model.predict(np.zeros((1, PHOTO_SIZE, PHOTO_SIZE, 3)), verbose=0)      # Keras can export only a model that has run
    model.export(MODELS / "photo_model.onnx", format="onnx", verbose=False)
    training = {"photos": {part: len(labels) for part, (_, labels) in data.items()}, "parameters": model.count_params(),
                "minutes": (time.time() - start) / 60, "validation_accuracy": {"stage_1": stage_1, "stage_2": stage_2}}
    (RESULTS / "photo_training.json").write_text(json.dumps(training, indent=2), encoding="utf-8")
    print(f"\nBest validation accuracy: stage 1 {max(stage_1):.1%}, stage 2 {max(stage_2):.1%}")
    print("The new model is saved. Next, measure it with:  python -m src.measure_photos")


if __name__ == "__main__":
    main()
