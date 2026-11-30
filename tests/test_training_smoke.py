import numpy as np
import pandas as pd
import pytest

from tabular_benchmark.tuning.runner import (
    _prepare_data,
    _train_trial,
)


@pytest.fixture
def synthetic_data():
    rng = np.random.default_rng(42)

    X = pd.DataFrame(
        rng.normal(size=(96, 4)),
        columns=["a", "b", "c", "d"],
    )

    classification_target = (
        X["a"] + X["b"] > 0
    ).astype(int).to_numpy()

    regression_target = (
        2.0 * X["a"]
        - 1.5 * X["b"]
        + 0.5 * X["c"]
        + rng.normal(scale=0.1, size=len(X))
    ).to_numpy(dtype=np.float32)

    return {
        "X_train": X.iloc[:72].reset_index(drop=True),
        "X_val": X.iloc[72:].reset_index(drop=True),
        "y_class_train": classification_target[:72],
        "y_class_val": classification_target[72:],
        "y_reg_train": regression_target[:72],
        "y_reg_val": regression_target[72:],
    }


def make_ft_config(task):
    return {
        "architecture": {
            "n_blocks": 1,
            "d_block": 32,
            "attention_n_heads": 4,
            "attention_dropout": 0.0,
            "ffn_d_hidden_multiplier": 1.3333333333,
            "ffn_dropout": 0.0,
            "ffn_activation": "ReGLU",
            "residual_dropout": 0.0,
        },
        "training": {
            "optimizer": "AdamW",
            "learning_rate": 0.0001,
            "weight_decay": 0.00001,
            "batch_size": 16,
            "patience": 2,
        },
    }


def make_tabnet_config(task):
    return {
        "architecture": {
            "n_d": 8,
            "n_a": 8,
            "n_steps": 3,
            "gamma": 1.3,
            "lambda_sparse": 0.001,
            "momentum": 0.02,
            "n_independent": 2,
            "n_shared": 2,
            "mask_type": "sparsemax",
            "cat_emb_dim": 1,
        },
        "training": {
            "optimizer": "Adam",
            "learning_rate": 0.01,
            "batch_size": 16,
            "virtual_batch_size": 8,
            "patience": 2,
        },
    }


@pytest.mark.parametrize(
    ("model_name", "config_factory"),
    [
        ("ft_transformer", make_ft_config),
        ("tabnet", make_tabnet_config),
    ],
)
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_real_training_smoke(
    synthetic_data,
    model_name,
    config_factory,
    task,
):
    dataset = synthetic_data

    if task == "classification":
        y_train = dataset["y_class_train"]
        y_val = dataset["y_class_val"]
    else:
        y_train = dataset["y_reg_train"]
        y_val = dataset["y_reg_val"]

    data = _prepare_data(
        dataset["X_train"],
        y_train,
        dataset["X_val"],
        y_val,
        task=task,
        numerical_features=("a", "b", "c", "d"),
        categorical_features=(),
    )

    result = _train_trial(
        model_name,
        task,
        config_factory(task),
        data,
        seed=42,
        global_training_config={
            "max_epochs": 3,
            "early_stopping": True,
        },
        device="cpu",
    )

    assert result.best_epoch >= 1
    assert result.epochs_trained >= 1
    assert result.epochs_trained <= 3

    assert np.isfinite(result.best_validation_loss)
    assert result.best_validation_loss >= 0

    assert "train_loss" in result.history
    assert "val_loss" in result.history

    assert len(result.history["train_loss"]) > 0
    assert len(result.history["train_loss"]) == len(
        result.history["val_loss"]
    )

    assert np.isfinite(result.history["train_loss"]).all()
    assert np.isfinite(result.history["val_loss"]).all()
