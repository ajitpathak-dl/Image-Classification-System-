"""Train every model, choose the best on validation data, then measure all of them on the test data.

    python -m src.train            # the full run, which writes to results/ and models/
    python -m src.train --quick    # a short check with fewer images, which writes to quick_run/
    python -m src.train --pca 50   # an experiment: how good is the SVM with 50 PCA features?
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.svm import SVC
from tensorflow import keras

from src.classes import CLASSES
from src.data import load_data
from src.features import make_features
from src.models import SEED, build_cnn, classical_models, feature_pipeline

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (the backend must be set first)

ROOT = Path(__file__).parent.parent
CNN = "CNN (TensorFlow)"


def train_classical(data):
    """Train the four models on pixels + HOG. Also train two of them without HOG, to see if HOG helps."""
    validation, test, seconds, without_hog = {}, {}, {}, {}
    for use_hog in (True, False):
        features = {part: make_features(images, use_hog) for part, (images, _) in data.items()}
        for name, model in classical_models().items():
            if not use_hog and name not in ("Logistic Regression", "SVM (RBF kernel)"):
                continue
            pipeline, start = feature_pipeline(model), time.time()
            pipeline.fit(features["train"], data["train"][1])
            took = time.time() - start
            val_accuracy = accuracy_score(data["val"][1], pipeline.predict(features["val"]))
            print(f"{name:22} {'pixels + HOG' if use_hog else 'pixels only ':12}  validation {val_accuracy:.4f}  ({took:.0f} s)",
                  flush=True)
            if use_hog:
                validation[name], seconds[name], test[name] = val_accuracy, took, pipeline.predict(features["test"])
            else:
                without_hog[name] = val_accuracy
    return validation, test, seconds, without_hog


def train_cnn(data, epochs):
    keras.utils.set_random_seed(SEED)
    model, start = build_cnn(), time.time()
    history = model.fit(
        data["train"][0][..., None], data["train"][1], validation_data=(data["val"][0][..., None], data["val"][1]),
        epochs=epochs, batch_size=128, verbose=2,
        callbacks=[
            keras.callbacks.ReduceLROnPlateau(factor=0.3, patience=2),                    # smaller steps when stuck
            keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),         # stop if it gets no better
        ])
    return model, history.history, time.time() - start


def export_cnn(cnn, path):
    """Save the CNN in the ONNX format, without the random flip, which is used only during training."""
    image = keras.Input((28, 28, 1), name="image")
    output = image
    for layer in cnn.layers:
        if not isinstance(layer, keras.layers.RandomFlip):
            output = layer(output)
    model = keras.Model(image, output)
    model.predict(np.zeros((1, 28, 28, 1)), verbose=0)
    model.export(path, format="onnx", verbose=False)


def try_pca(data, components):
    """Print the SVM's validation accuracy with a different number of PCA features. Nothing is saved."""
    features = {part: make_features(data[part][0]) for part in ("train", "val")}
    pipeline = feature_pipeline(SVC(C=10, gamma="scale"), components).fit(features["train"], data["train"][1])
    accuracy = accuracy_score(data["val"][1], pipeline.predict(features["val"]))
    kept = pipeline[1].explained_variance_ratio_.sum()
    print(f"SVM with {components} PCA features: validation {accuracy:.1%} (keeps {kept:.0%} of the variation)")


def save_charts(folder, history, labels, predictions):
    figure, axis = plt.subplots(figsize=(6.5, 4))
    epochs = range(1, len(history["accuracy"]) + 1)
    axis.plot(epochs, history["accuracy"], label="Training", color="#94a3b8", linewidth=2)
    axis.plot(epochs, history["val_accuracy"], label="Validation", color="#1d4ed8", linewidth=2)
    axis.set(xlabel="Epoch", ylabel="Accuracy", title="CNN accuracy after each epoch")
    axis.xaxis.get_major_locator().set_params(integer=True)
    axis.legend(frameon=False)
    axis.spines[["top", "right"]].set_visible(False)
    figure.savefig(folder / "training_curve.png", dpi=140, bbox_inches="tight")

    figure, axis = plt.subplots(figsize=(7.5, 7))
    ConfusionMatrixDisplay(confusion_matrix(labels, predictions), display_labels=CLASSES).plot(
        ax=axis, cmap="Blues", colorbar=False, xticks_rotation=45)
    axis.set(title="CNN on the test images", xlabel="Predicted class", ylabel="True class")
    figure.savefig(folder / "confusion_matrix.png", dpi=140, bbox_inches="tight")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="a short check that everything runs")
    parser.add_argument("--pca", type=int, help="only test the SVM with this many PCA features")
    args = parser.parse_args()
    if args.pca:
        return try_pca(load_data(), args.pca)
    quick = args.quick
    folder = ROOT / ("quick_run" if quick else "results")
    folder.mkdir(exist_ok=True)

    data = load_data()
    if quick:
        data = {part: (images[:3000], labels[:3000]) for part, (images, labels) in data.items()}

    validation, test, seconds, without_hog = train_classical(data)
    cnn, history, seconds[CNN] = train_cnn(data, epochs=2 if quick else 20)
    probabilities = {part: cnn.predict(images[..., None], verbose=0) for part, (images, _) in data.items()}
    validation[CNN] = accuracy_score(data["val"][1], probabilities["val"].argmax(1))
    test[CNN] = probabilities["test"].argmax(1)

    labels, winner = data["test"][1], max(validation, key=validation.get)
    confidence, correct = probabilities["test"].max(1), test[CNN] == labels
    results = {
        "chosen_on_validation": winner,
        "models": {name: {"validation_accuracy": validation[name], "test_accuracy": accuracy_score(labels, test[name]),
                          "test_macro_f1": f1_score(labels, test[name], average="macro"), "training_seconds": seconds[name]}
                   for name in sorted(test, key=lambda name: -validation[name])},
        "validation_accuracy_without_hog": without_hog,
        "cnn": {
            "parameters": cnn.count_params(), "epochs": len(history["accuracy"]),
            "training_accuracy": accuracy_score(data["train"][1], probabilities["train"].argmax(1)),
            "confidence_when_right": float(confidence[correct].mean()),
            "confidence_when_wrong": float(confidence[~correct].mean()),
            "test_errors": int((~correct).sum()), "errors_above_90_percent_confidence": int((confidence[~correct] > 0.9).sum()),
            "per_class": classification_report(labels, test[CNN], target_names=CLASSES, output_dict=True),
        },
        "history": {key: [float(value) for value in values] for key, values in history.items()},
    }
    (folder / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    np.savez_compressed(folder / "test_predictions.npz", labels=labels, **{"cnn": test[CNN], "svm": test["SVM (RBF kernel)"]})
    save_charts(folder, history, labels, test[CNN])
    if not quick:
        (ROOT / "models").mkdir(exist_ok=True)
        export_cnn(cnn, ROOT / "models" / "cnn.onnx")

    if quick:
        print("\nThis quick run only checks that the code works. Its numbers mean nothing.")
    print(f"\nBest on validation: {winner}\n\n{'Model':24}{'Validation':>12}{'Test':>10}{'Macro F1':>10}")
    for name, row in results["models"].items():
        print(f"{name:24}{row['validation_accuracy']:>12.1%}{row['test_accuracy']:>10.1%}{row['test_macro_f1']:>10.3f}")


if __name__ == "__main__":
    main()
