import numpy as np
import pandas as pd

from tabular_benchmark.experiments.runner import run_single_experiment


def test_ft_transformer_full_experiment_cpu():
    rng = np.random.default_rng(42)

    X = pd.DataFrame(
        rng.normal(size=(120, 4)),
        columns=[f"feature_{i}" for i in range(4)],
    )
    y = pd.Series(
        (X["feature_0"] + X["feature_1"] > 0).astype(int),
        name="target",
    )

    dataset = type("Dataset", (), {
        "name": "synthetic_integration",
        "X": X,
        "y": y,
        "numerical_features": tuple(X.columns),
        "categorical_features": (),
    })()

    result = run_single_experiment(
        dataset=dataset,
        model_name="ft_transformer",
        task="classification",
        split_config={
            "test_size": 0.30,
            "classification_stratified": True,
        },
        tuning_config={
            "validation_fraction": 0.1285714286,
            "validation_split_seed": 501,
            "search_seed": 502,
            "n_iter": 1,
        },
        training_config={
            "max_epochs": 2,
            "early_stopping": True,
            "batch_size": 32,
            "patience": 2,
        },
        model_config={},
        master_seed=42,
        device="cpu",
    )

    assert result.dataset_name == "synthetic_integration"
    assert result.model_name == "ft_transformer"
    assert result.best_trial_number == 1
    assert np.isfinite(result.best_validation_score)
    assert 0.0 <= result.test_score <= 1.0

def test_tabnet_full_experiment_cpu():
    rng = np.random.default_rng(42)

    X = pd.DataFrame(
        rng.normal(size=(120, 4)),
        columns=[f"feature_{i}" for i in range(4)],
    )
    y = pd.Series(
        (X["feature_0"] + X["feature_1"] > 0).astype(int),
        name="target",
    )

    dataset = type("Dataset", (), {
        "name": "synthetic_integration",
        "X": X,
        "y": y,
        "numerical_features": tuple(X.columns),
        "categorical_features": (),
    })()

    result = run_single_experiment(
        dataset=dataset,
        model_name="tabnet",
        task="classification",
        split_config={
            "test_size": 0.30,
            "classification_stratified": True,
        },
        tuning_config={
            "validation_fraction": 0.1285714286,
            "validation_split_seed": 501,
            "search_seed": 502,
            "n_iter": 1,
        },
        training_config={
            "max_epochs": 2,
            "early_stopping": True,
            "batch_size": 32,
            "virtual_batch_size": 16,
            "patience": 2,
        },
        model_config={},
        master_seed=42,
        device="cpu",
    )

    assert result.dataset_name == "synthetic_integration"
    assert result.model_name == "tabnet"
    assert result.best_trial_number == 1
    assert np.isfinite(result.best_validation_score)
    assert 0.0 <= result.test_score <= 1.0