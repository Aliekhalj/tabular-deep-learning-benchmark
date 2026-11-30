import pytest
import torch

from tabular_benchmark.training.results import TrainingResult


def test_training_result_creation():
    model = torch.nn.Linear(4, 1)

    result = TrainingResult(
        model=model,
        best_epoch=12,
        best_validation_loss=0.25,
        epochs_trained=20,
        history={
            "train_loss": [0.8, 0.6],
            "val_loss": [0.7, 0.5],
        },
    )

    assert result.model is model
    assert result.best_epoch == 12
    assert result.best_validation_loss == 0.25
    assert result.epochs_trained == 20
    assert result.history["train_loss"] == [0.8, 0.6]


def test_training_result_supports_tabnet_estimator():
    model = object()

    result = TrainingResult(
        model=model,
        best_epoch=5,
        best_validation_loss=0.4,
        epochs_trained=5,
        history={"train_loss": [0.6], "val_loss": [0.4]},
    )

    assert result.model is model


def test_training_result_is_independent_between_instances():
    first = TrainingResult(
        model=None,
        best_epoch=1,
        best_validation_loss=1.0,
        epochs_trained=1,
        history={"train_loss": [1.0]},
    )

    second = TrainingResult(
        model=None,
        best_epoch=1,
        best_validation_loss=1.0,
        epochs_trained=1,
        history={"train_loss": [1.0]},
    )

    first.history["train_loss"].append(0.5)

    assert second.history["train_loss"] == [1.0]
