"""Measure the photo model on real photos that it has never seen. This does not need TensorFlow.

    python -m src.measure_photos

It uses the saved model in exactly the same way as the demo. The small CNN from part 1 is measured on the same photos.
"""
import json
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, confusion_matrix

from src.classes import PHOTO_CLASSES, SHARED
from src.photos import list_photos
from src.predict import SURE, photo_probabilities, predict_with_small_cnn

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (the backend must be set first)

RESULTS = Path(__file__).parent.parent / "results"
NAMES = list(PHOTO_CLASSES.values())


def main():
    paths, labels = list_photos("test")
    probabilities = np.stack([photo_probabilities(Image.open(path)) for path in paths])
    answers, sure = probabilities.argmax(1), probabilities.max(1) >= SURE
    matrix = confusion_matrix(labels, answers)
    report = classification_report(labels, answers, target_names=NAMES, output_dict=True)

    shared = [i for i, path in enumerate(paths) if path.parent.name in SHARED]       # types that both models know
    small_cnn = [predict_with_small_cnn(Image.open(paths[i]))[0][0] in SHARED[paths[i].parent.name] for i in shared]
    results = {
        "photos": len(labels), "accuracy": accuracy_score(labels, answers), "macro_f1": report["macro avg"]["f1-score"],
        "when_sure": {"photos": int(sure.sum()), "accuracy": accuracy_score(labels[sure], answers[sure])},
        "when_not_sure": {"photos": int((~sure).sum()), "accuracy": accuracy_score(labels[~sure], answers[~sure])},
        "types_that_both_models_know": {"photos": len(shared), "small_cnn": float(np.mean(small_cnn)),
                                        "photo_model": accuracy_score(labels[shared], answers[shared])},
        "per_class": report, "confusion_matrix": matrix.tolist(),
    }
    (RESULTS / "photo_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    figure, axis = plt.subplots(figsize=(7.5, 7))
    ConfusionMatrixDisplay(matrix, display_labels=NAMES).plot(ax=axis, cmap="Blues", colorbar=False, xticks_rotation=45)
    axis.set(title="Photo model on the real test photos", xlabel="Predicted type", ylabel="True type")
    figure.savefig(RESULTS / "photo_confusion_matrix.png", dpi=140, bbox_inches="tight")

    both = results["types_that_both_models_know"]
    print(f"All {len(labels)} test photos: {results['accuracy']:.1%} right (macro F1 {results['macro_f1']:.3f})")
    print(f"The {both['photos']} photos of types that both models know: "
          f"small CNN {both['small_cnn']:.1%}, photo model {both['photo_model']:.1%}")


if __name__ == "__main__":
    main()
