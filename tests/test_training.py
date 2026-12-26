"""Tests for the training code. They are skipped on a computer where TensorFlow cannot run."""
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("tensorflow", reason="TensorFlow cannot run on this computer", exc_type=ImportError)

from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score  # noqa: E402

from src.data import load_data  # noqa: E402
from src.features import make_features  # noqa: E402
from src.models import build_cnn, feature_pipeline  # noqa: E402
from src.predict import cnn_probabilities  # noqa: E402
from src.train_photos import build_model  # noqa: E402

METRICS = Path(__file__).parent.parent / "results" / "metrics.json"


@pytest.fixture(scope="module")
def data():
    return load_data()


def test_split_sizes_and_balance(data):
    assert [len(data[part][0]) for part in ("train", "val", "test")] == [50_000, 10_000, 10_000]
    assert np.bincount(data["train"][1]).tolist() == [5_000] * 10
    assert 0 <= data["train"][0].min() and data["train"][0].max() <= 1


def test_feature_counts(data):
    images = data["val"][0][:3]
    assert make_features(images).shape == (3, 784 + 324)
    assert make_features(images, use_hog=False).shape == (3, 784)


def test_scaler_and_pca_are_fitted_on_training_data_only(data):
    features, labels = make_features(data["train"][0][:400]), data["train"][1][:400]
    pipeline = feature_pipeline(LogisticRegression(max_iter=300)).fit(features, labels)
    assert np.allclose(pipeline[0].mean_, features.mean(axis=0), atol=1e-4)
    assert pipeline[1].n_components_ == 150


def test_cnn_size():
    assert build_cnn().count_params() == 468_394


def test_exported_model_gives_the_published_accuracy(data):
    images, labels = data["test"]
    published = json.loads(METRICS.read_text(encoding="utf-8"))["models"]["CNN (TensorFlow)"]["test_accuracy"]
    assert accuracy_score(labels, cnn_probabilities(images).argmax(1)) == pytest.approx(published, abs=0.0005)


def test_photo_model_first_trains_only_the_new_layer():
    _, model, _ = build_model(weights=None)
    assert sum(np.prod(weight.shape) for weight in model.trainable_weights) == 1280 * 10 + 10
