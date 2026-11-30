import numpy as np
import pytest
import torch

from tabular_benchmark.models.mlp import MLPModel
from tabular_benchmark.training.mlp import MLPTrainer


@pytest.fixture
def classification_data():
    rng = np.random.default_rng(42)

    X_num = rng.normal(size=(100, 3)).astype(np.float32)
    X_cat = rng.integers(0, 5, size=(100, 2), dtype=np.int64)
    y = ((X_num[:, 0] + X_num[:, 1]) > 0).astype(np.int64)

    return X_num, X_cat, y


@pytest.fixture
def regression_data():
    rng = np.random.default_rng(42)

    X_num = rng.normal(size=(100, 3)).astype(np.float32)
    X_cat = rng.integers(0, 5, size=(100, 2), dtype=np.int64)
    y = (
        2 * X_num[:, 0] - X_num[:, 1]
        + X_cat[:, 0] * 0.5
    ).astype(np.float32)

    return X_num, X_cat, y


def test_classification_fit(classification_data):
    X_num, X_cat, y = classification_data

    model = MLPModel(
        n_cont_features=3,
        cat_cardinalities=[5, 5],
        task="classification",
        output_dim=2,
    )

    trainer = MLPTrainer(
        model,
        "classification",
        {
            "max_epochs": 5,
            "batch_size": 16,
            "patience": 3,
        },
        device="cpu",
    )

    result = trainer.fit(
        X_train_num=X_num[:80],
        X_train_cat=X_cat[:80],
        y_train=y[:80],
        X_val_num=X_num[80:],
        X_val_cat=X_cat[80:],
        y_val=y[80:],
    )

    assert result.best_epoch >= 1
    assert result.best_epoch <= result.epochs_trained <= 5
    assert np.isfinite(result.best_validation_loss)
    assert len(result.history["train_loss"]) == result.epochs_trained
    assert len(result.history["val_loss"]) == result.epochs_trained


def test_regression_fit(regression_data):
    X_num, X_cat, y = regression_data

    model = MLPModel(
        n_cont_features=3,
        cat_cardinalities=[5, 5],
        task="regression",
        output_dim=1,
    )

    trainer = MLPTrainer(
        model,
        "regression",
        {"max_epochs": 5, "batch_size": 16},
        device="cpu",
    )

    result = trainer.fit(
        X_train_num=X_num[:80],
        X_train_cat=X_cat[:80],
        y_train=y[:80],
        X_val_num=X_num[80:],
        X_val_cat=X_cat[80:],
        y_val=y[80:],
    )

    assert result.best_epoch >= 1
    assert np.isfinite(result.best_validation_loss)


def test_fixed_epoch_training(classification_data):
    X_num, X_cat, y = classification_data

    model = MLPModel(
        n_cont_features=3,
        cat_cardinalities=[5, 5],
        task="classification",
        output_dim=2,
    )

    trainer = MLPTrainer(
        model,
        "classification",
        {"max_epochs": 4, "batch_size": 16},
        device="cpu",
    )

    returned_model = trainer.fit_fixed_epochs(
        X_train_num=X_num,
        X_train_cat=X_cat,
        y_train=y,
    )

    assert returned_model is model


def test_numerical_only_training(regression_data):
    X_num, _, y = regression_data

    model = MLPModel(
        n_cont_features=3,
        cat_cardinalities=[],
        task="regression",
        output_dim=1,
    )

    trainer = MLPTrainer(
        model,
        "regression",
        {"max_epochs": 3},
        device="cpu",
    )

    result = trainer.fit(
        X_train_num=X_num[:80],
        X_train_cat=None,
        y_train=y[:80],
        X_val_num=X_num[80:],
        X_val_cat=None,
        y_val=y[80:],
    )

    assert result.best_epoch >= 1


def test_categorical_only_training(classification_data):
    _, X_cat, y = classification_data

    model = MLPModel(
        n_cont_features=0,
        cat_cardinalities=[5, 5],
        task="classification",
        output_dim=2,
    )

    trainer = MLPTrainer(
        model,
        "classification",
        {"max_epochs": 3},
        device="cpu",
    )

    result = trainer.fit(
        X_train_num=None,
        X_train_cat=X_cat[:80],
        y_train=y[:80],
        X_val_num=None,
        X_val_cat=X_cat[80:],
        y_val=y[80:],
    )

    assert result.best_epoch >= 1


def test_rejects_unseen_validation_classes():
    model = MLPModel(
        n_cont_features=2,
        cat_cardinalities=[],
        task="classification",
        output_dim=3,
    )

    trainer = MLPTrainer(
        model,
        "classification",
        {"max_epochs": 2},
        device="cpu",
    )

    X_train = np.ones((4, 2), dtype=np.float32)
    X_val = np.ones((2, 2), dtype=np.float32)

    with pytest.raises(ValueError, match="not seen in training"):
        trainer.fit(
            X_train_num=X_train,
            X_train_cat=None,
            y_train=np.array([0, 1, 0, 1]),
            X_val_num=X_val,
            X_val_cat=None,
            y_val=np.array([0, 2]),
        )


def test_rejects_mismatched_feature_dimensions():
    model = MLPModel(
        n_cont_features=3,
        cat_cardinalities=[],
        task="regression",
        output_dim=1,
    )

    trainer = MLPTrainer(
        model,
        "regression",
        {"max_epochs": 2},
        device="cpu",
    )

    with pytest.raises(ValueError, match="dimensions must match"):
        trainer.fit(
            X_train_num=np.ones((4, 3), dtype=np.float32),
            X_train_cat=None,
            y_train=np.ones(4),
            X_val_num=np.ones((2, 2), dtype=np.float32),
            X_val_cat=None,
            y_val=np.ones(2),
        )


@pytest.mark.parametrize(
    "config",
    [
        {"max_epochs": 0},
        {"batch_size": 0},
        {"patience": 0},
        {"min_delta": -1},
        {"learning_rate": 0},
        {"weight_decay": -1},
    ],
)
def test_rejects_invalid_training_config(config):
    model = MLPModel(
        n_cont_features=2,
        cat_cardinalities=[],
        task="regression",
        output_dim=1,
    )

    with pytest.raises(ValueError):
        MLPTrainer(model, "regression", config, device="cpu")
