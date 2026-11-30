import numpy as np
import pytest

from tabular_benchmark.models.tabnet import TabNetModel


def make_classification_data(n_samples=120, n_features=5, seed=42):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_samples, n_features)).astype(np.float32)
    y = (X[:, 0] + X[:, 1] > 0).astype(np.int64)
    return X, y


def make_regression_data(n_samples=120, n_features=5, seed=42):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_samples, n_features)).astype(np.float32)
    y = (2 * X[:, 0] - X[:, 1]).astype(np.float32)
    return X, y


def small_training_config():
    return {
        "max_epochs": 3,
        "patience": 0,
        "batch_size": 32,
        "virtual_batch_size": 16,
        "drop_last": False,
    }


def test_classification_fit_and_predict():
    X, y = make_classification_data()

    model = TabNetModel(
        task="classification",
        training=small_training_config(),
        device_name="cpu",
    )

    model.fit(X[:90], y[:90], X_val=X[90:], y_val=y[90:])

    predictions = model.predict(X[90:])
    probabilities = model.predict_proba(X[90:])

    assert predictions.shape == (30,)
    assert probabilities.shape == (30, 2)
    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)


def test_regression_fit_and_predict():
    X, y = make_regression_data()

    model = TabNetModel(
        task="regression",
        training=small_training_config(),
        device_name="cpu",
    )

    model.fit(X[:90], y[:90], X_val=X[90:], y_val=y[90:])

    predictions = model.predict(X[90:])

    assert predictions.shape == (30,)
    assert np.isfinite(predictions).all()


def test_categorical_features():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(120, 4)).astype(np.float32)

    # Feature 1 represents an integer-encoded categorical variable.
    X[:, 1] = rng.integers(0, 4, size=120)

    y = (X[:, 0] + X[:, 1] > 1).astype(np.int64)

    model = TabNetModel(
        task="classification",
        cat_idxs=[1],
        cat_dims=[4],
        training=small_training_config(),
        device_name="cpu",
    )

    model.fit(X[:90], y[:90], X_val=X[90:], y_val=y[90:])

    assert model.predict(X[90:]).shape == (30,)


def test_invalid_task():
    with pytest.raises(ValueError, match="task"):
        TabNetModel(task="invalid")


def test_mismatched_categorical_metadata():
    with pytest.raises(ValueError, match="same length"):
        TabNetModel(
            task="classification",
            cat_idxs=[1],
            cat_dims=[],
        )


def test_duplicate_categorical_indices():
    with pytest.raises(ValueError, match="duplicates"):
        TabNetModel(
            task="classification",
            cat_idxs=[1, 1],
            cat_dims=[3, 4],
        )


def test_negative_categorical_index():
    with pytest.raises(ValueError, match="negative"):
        TabNetModel(
            task="classification",
            cat_idxs=[-1],
            cat_dims=[3],
        )


def test_invalid_categorical_dimension():
    with pytest.raises(ValueError, match="at least 2"):
        TabNetModel(
            task="classification",
            cat_idxs=[1],
            cat_dims=[1],
        )


def test_predict_before_fit():
    model = TabNetModel(task="classification", device_name="cpu")
    X = np.ones((5, 2), dtype=np.float32)

    with pytest.raises(RuntimeError, match="fitted"):
        model.predict(X)


def test_predict_proba_for_regression():
    model = TabNetModel(task="regression", device_name="cpu")
    X = np.ones((5, 2), dtype=np.float32)

    with pytest.raises(RuntimeError, match="classification"):
        model.predict_proba(X)


def test_dataframe_input_rejected():
    import pandas as pd

    model = TabNetModel(task="classification", device_name="cpu")
    X = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})

    with pytest.raises(TypeError, match="NumPy"):
        model._validate_X(X, name="X")


def test_invalid_input_dimensions():
    model = TabNetModel(task="classification", device_name="cpu")

    with pytest.raises(ValueError, match="2D"):
        model._validate_X(np.ones(5), name="X")


def test_non_finite_input():
    model = TabNetModel(task="classification", device_name="cpu")
    X = np.array([[1.0, np.nan], [2.0, 3.0]])

    with pytest.raises(ValueError, match="finite"):
        model._validate_X(X, name="X")


def test_mismatched_validation_arguments():
    model = TabNetModel(task="classification", device_name="cpu")
    X, y = make_classification_data()

    with pytest.raises(ValueError, match="both"):
        model.fit(X, y, X_val=X[:10])


def test_mismatched_training_lengths():
    model = TabNetModel(task="classification", device_name="cpu")
    X, y = make_classification_data()

    with pytest.raises(ValueError, match="equal lengths"):
        model.fit(X, y[:-1])


def test_single_class_classification():
    model = TabNetModel(task="classification", device_name="cpu")
    X = np.ones((20, 3), dtype=np.float32)
    y = np.zeros(20, dtype=np.int64)

    with pytest.raises(ValueError, match="two training classes"):
        model.fit(X, y)


import tomllib
from pathlib import Path

import torch


def test_project_tabnet_config():
    config_path = (
        Path(__file__).resolve().parents[1]
        / "configs"
        / "models"
        / "tabnet.toml"
    )

    with config_path.open("rb") as file:
        config = tomllib.load(file)

    X, y = make_classification_data()

    training = config["training"].copy()

    # Keep this integration test short.
    training.update(
        {
            "max_epochs": 2,
            "patience": 0,
            "batch_size": 32,
            "virtual_batch_size": 16,
            "drop_last": False,
        }
    )

    model = TabNetModel(
        task="classification",
        architecture=config["architecture"],
        training=training,
        device_name="cpu",
    )

    estimator = model._build_estimator()

    assert estimator.optimizer_fn is torch.optim.Adam

    model.fit(X[:90], y[:90], X_val=X[90:], y_val=y[90:])

    assert model.predict(X[90:]).shape == (30,)

def test_categorical_values_must_be_integers():
    model = TabNetModel(
        task="classification",
        cat_idxs=[1],
        cat_dims=[4],
        device_name="cpu",
    )

    X = np.array([[1.0, 1.5], [2.0, 2.0]])

    with pytest.raises(ValueError, match="must contain integers"):
        model._validate_X(X, name="X")


def test_categorical_values_must_be_nonnegative():
    model = TabNetModel(
        task="classification",
        cat_idxs=[1],
        cat_dims=[4],
        device_name="cpu",
    )

    X = np.array([[1.0, -1.0], [2.0, 2.0]])

    with pytest.raises(ValueError, match=r"\[0, 3\]"):
        model._validate_X(X, name="X")


def test_categorical_values_must_be_below_cardinality():
    model = TabNetModel(
        task="classification",
        cat_idxs=[1],
        cat_dims=[4],
        device_name="cpu",
    )

    X = np.array([[1.0, 4.0], [2.0, 2.0]])

    with pytest.raises(ValueError, match=r"\[0, 3\]"):
        model._validate_X(X, name="X")