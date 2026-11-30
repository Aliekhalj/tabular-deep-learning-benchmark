from types import SimpleNamespace

import numpy as np
import pytest

from tabular_benchmark.training.tabnet import TabNetTrainer


class FakeTabNetModel:
    def __init__(self, task, history=None):
        self.task = task
        self.estimator = None
        self.fake_history = history

    def fit(self, X_train, y_train, *, X_val, y_val):
        self.estimator = SimpleNamespace(
            history=SimpleNamespace(history=self.fake_history)
        )
        return self


@pytest.fixture
def classification_history():
    return {
        "loss": [0.8, 0.6, 0.4],
        "lr": [0.02, 0.02, 0.02],
        "val_0_logloss": [0.7, 0.5, 0.6],
    }


@pytest.fixture
def training_data():
    X_train = np.random.default_rng(42).normal(size=(64, 4))
    y_train = np.tile([0, 1], 32)

    X_val = np.random.default_rng(43).normal(size=(16, 4))
    y_val = np.tile([0, 1], 8)

    return X_train, y_train, X_val, y_val


def test_classification_training(
    classification_history,
    training_data,
):
    model = FakeTabNetModel("classification", classification_history)
    trainer = TabNetTrainer(model)

    X_train, y_train, X_val, y_val = training_data

    result = trainer.fit(
        X_train,
        y_train,
        X_val=X_val,
        y_val=y_val,
    )

    assert result.model is model
    assert result.best_epoch == 2
    assert result.best_validation_loss == 0.5
    assert result.epochs_trained == 3
    assert result.history["train_loss"] == [0.8, 0.6, 0.4]
    assert result.history["val_loss"] == [0.7, 0.5, 0.6]


def test_regression_training(training_data):
    history = {
        "loss": [1.2, 0.8, 0.5],
        "lr": [0.02, 0.02, 0.02],
        "val_0_mse": [1.0, 0.6, 0.7],
    }

    model = FakeTabNetModel("regression", history)
    trainer = TabNetTrainer(model)

    X_train, _, X_val, _ = training_data
    y_train = np.random.default_rng(44).normal(size=64)
    y_val = np.random.default_rng(45).normal(size=16)

    result = trainer.fit(
        X_train,
        y_train,
        X_val=X_val,
        y_val=y_val,
    )

    assert result.best_epoch == 2
    assert result.best_validation_loss == 0.6


def test_invalid_task():
    model = FakeTabNetModel("invalid")

    with pytest.raises(ValueError, match="model.task"):
        TabNetTrainer(model)


def test_empty_validation_data(training_data):
    model = FakeTabNetModel("classification", {
        "loss": [0.5],
        "val_0_logloss": [0.4],
    })

    trainer = TabNetTrainer(model)

    X_train, y_train, _, _ = training_data

    with pytest.raises(ValueError, match="empty"):
        trainer.fit(
            X_train,
            y_train,
            X_val=np.empty((0, 4)),
            y_val=np.empty(0, dtype=int),
        )


def test_missing_validation_metric(training_data):
    model = FakeTabNetModel(
        "classification",
        {"loss": [0.5]},
    )

    trainer = TabNetTrainer(model)
    X_train, y_train, X_val, y_val = training_data

    with pytest.raises(RuntimeError, match="validation metric"):
        trainer.fit(
            X_train,
            y_train,
            X_val=X_val,
            y_val=y_val,
        )

def test_classification_rejects_auc_as_validation_loss(training_data):
    model = FakeTabNetModel(
        "classification",
        {
            "loss": [0.5],
            "val_0_auc": [0.9],
        },
    )

    trainer = TabNetTrainer(model)
    X_train, y_train, X_val, y_val = training_data

    with pytest.raises(
        RuntimeError,
        match="expected validation metric: val_0_logloss",
    ):
        trainer.fit(
            X_train,
            y_train,
            X_val=X_val,
            y_val=y_val,
        )


def test_mismatched_training_lengths(training_data):
    model = FakeTabNetModel(
        "classification",
        {"loss": [0.5], "val_0_logloss": [0.4]},
    )

    trainer = TabNetTrainer(model)
    X_train, y_train, X_val, y_val = training_data

    with pytest.raises(ValueError, match="equal lengths"):
        trainer.fit(
            X_train,
            y_train[:-1],
            X_val=X_val,
            y_val=y_val,
        )

def test_mismatched_feature_dimensions(training_data):
    model = FakeTabNetModel(
        "classification",
        {"loss": [0.5], "val_0_logloss": [0.4]},
    )

    trainer = TabNetTrainer(model)
    X_train, y_train, X_val, y_val = training_data

    with pytest.raises(
        ValueError,
        match="feature dimensions must match",
    ):
        trainer.fit(
            X_train,
            y_train,
            X_val=X_val[:, :3],
            y_val=y_val,
        )

def test_validation_rejects_unseen_classes(training_data):
    model = FakeTabNetModel(
        "classification",
        {"loss": [0.5], "val_0_logloss": [0.4]},
    )

    trainer = TabNetTrainer(model)
    X_train, y_train, X_val, y_val = training_data

    y_val[0] = 2

    with pytest.raises(
        ValueError,
        match="classes not seen in training",
    ):
        trainer.fit(
            X_train,
            y_train,
            X_val=X_val,
            y_val=y_val,
        )

def test_single_class_validation_is_allowed(training_data):
    model = FakeTabNetModel(
        "classification",
        {
            "loss": [0.5, 0.4],
            "val_0_logloss": [0.6, 0.5],
        },
    )

    trainer = TabNetTrainer(model)
    X_train, y_train, X_val, _ = training_data

    y_val = np.zeros(16, dtype=int)

    result = trainer.fit(
        X_train,
        y_train,
        X_val=X_val,
        y_val=y_val,
    )

    assert result.best_epoch == 2
    assert result.best_validation_loss == 0.5