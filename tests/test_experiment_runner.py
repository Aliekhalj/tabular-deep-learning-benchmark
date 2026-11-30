from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier, DummyRegressor

from tabular_benchmark.experiments import runner as experiment_runner
from tabular_benchmark.tuning.results import TrialResult, TuningResult


@pytest.fixture
def synthetic_dataset():
    rng = np.random.default_rng(42)
    X = pd.DataFrame(
        rng.normal(size=(200, 2)),
        columns=["feature_1", "feature_2"],
    )

    y = pd.Series(
        (X["feature_1"] + X["feature_2"] > 0).astype(int),
        name="target",
    )

    return SimpleNamespace(
        name="synthetic",
        X=X,
        y=y,
        numerical_features=("feature_1", "feature_2"),
        categorical_features=(),
    )


@pytest.fixture
def successful_tuning_result():
    trial = TrialResult(
        trial_number=1,
        config={},
        status="success",
        validation_score=0.8,
    )

    return TuningResult(
        model_name="RandomForest",
        task="classification",
        trials=[trial],
        best_trial_number=1,
        best_config={},
        selection_metric="accuracy",
        best_validation_score=0.8,
    )


def test_run_single_experiment_refits_baseline_and_evaluates_test(
    synthetic_dataset,
    successful_tuning_result,
    monkeypatch,
):
    monkeypatch.setattr(
        experiment_runner,
        "run_baseline_random_search",
        lambda **kwargs: successful_tuning_result,
    )

    monkeypatch.setattr(
        experiment_runner,
        "build_baseline_models",
        lambda **kwargs: {
            "RandomForest": DummyClassifier(strategy="most_frequent"),
        },
    )

    result = experiment_runner.run_single_experiment(
        dataset=synthetic_dataset,
        model_name="RandomForest",
        task="classification",
        split_config={
            "test_size": 0.30,
            "classification_stratified": True,
        },
        tuning_config={
            "validation_fraction": 0.1285714286,
            "validation_split_seed": 501,
            "search_seed": 502,
            "n_iter": 50,
        },
        training_config={"max_epochs": 3},
        master_seed=42,
        device="cpu",
    )

    assert result.dataset_name == "synthetic"
    assert result.task == "classification"
    assert result.model_name == "RandomForest"
    assert result.selection_metric == "accuracy"
    assert result.best_validation_score == 0.8
    assert result.best_trial_number == 1
    assert 0.0 <= result.test_score <= 1.0
    assert result.tuning_result is successful_tuning_result

class FakeFTModel:
    def __init__(self, task):
        import torch

        self.task = task
        self.parameter = torch.nn.Parameter(torch.zeros(1))

    def parameters(self):
        return iter([self.parameter])

    def eval(self):
        return self

    def __call__(self, X_num, X_cat):
        import torch

        n_samples = X_num.shape[0]

        if self.task == "classification":
            return torch.zeros(
                (n_samples, 2),
                device=X_num.device,
            ) + self.parameter

        return torch.zeros(
            n_samples,
            device=X_num.device,
        ) + self.parameter


class FakeFTTrainer:
    def __init__(self, model, task, training_config, device):
        self.model = model

    def fit_fixed_epochs(self, X_train_num, X_train_cat, y_train):
        return self.model


def test_run_single_experiment_refits_ft_transformer(
    synthetic_dataset,
    monkeypatch,
):
    trial_config = {
        "architecture": {
            "n_blocks": 3,
            "d_block": 64,
            "attention_n_heads": 8,
            "attention_dropout": 0.1,
            "ffn_d_hidden_multiplier": 2.0,
            "ffn_dropout": 0.1,
            "ffn_activation": "ReGLU",
            "residual_dropout": 0.0,
        },
        "training": {
            "learning_rate": 0.001,
            "weight_decay": 0.00001,
        },
    }

    trial = TrialResult(
        trial_number=1,
        config=trial_config,
        status="success",
        best_epoch=2,
        validation_score=0.8,
    )

    tuning_result = TuningResult(
        model_name="ft_transformer",
        task="classification",
        trials=[trial],
        best_trial_number=1,
        best_config=trial_config,
        selection_metric="accuracy",
        best_validation_score=0.8,
    )

    monkeypatch.setattr(
        experiment_runner,
        "run_random_search",
        lambda **kwargs: tuning_result,
    )

    monkeypatch.setattr(
        experiment_runner,
        "build_model",
        lambda *args, **kwargs: FakeFTModel(args[1]),
    )

    monkeypatch.setattr(
        experiment_runner,
        "FTTransformerTrainer",
        FakeFTTrainer,
    )

    result = experiment_runner.run_single_experiment(
        dataset=synthetic_dataset,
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
            "n_iter": 50,
        },
        training_config={
            "max_epochs": 3,
            "early_stopping": True,
        },
        model_config={},
        master_seed=42,
        device="cpu",
    )

    assert result.model_name == "ft_transformer"
    assert result.selection_metric == "accuracy"
    assert result.best_trial_number == 1
    assert 0.0 <= result.test_score <= 1.0

def test_run_single_experiment_refits_tabnet(
    synthetic_dataset,
    monkeypatch,
):
    trial_config = {
        "architecture": {
            "n_d": 8,
            "n_a": 8,
            "n_steps": 3,
            "gamma": 1.3,
            "lambda_sparse": 0.001,
            "momentum": 0.02,
            "mask_type": "sparsemax",
        },
        "training": {
            "learning_rate": 0.02,
            "batch_size": 32,
            "virtual_batch_size": 16,
        },
    }

    trial = TrialResult(
        trial_number=1,
        config=trial_config,
        status="success",
        best_epoch=2,
        validation_score=0.8,
    )

    tuning_result = TuningResult(
        model_name="tabnet",
        task="classification",
        trials=[trial],
        best_trial_number=1,
        best_config=trial_config,
        selection_metric="accuracy",
        best_validation_score=0.8,
    )

    captured = {}

    class FakeTabNetModel:
        def fit(self, X, y):
            captured["fit"] = True

        def predict(self, X):
            return np.zeros(len(X), dtype=int)

    def fake_build_model(*args, **kwargs):
        captured["model_config"] = kwargs["model_config"]
        return FakeTabNetModel()

    monkeypatch.setattr(
        experiment_runner,
        "run_random_search",
        lambda **kwargs: tuning_result,
    )

    monkeypatch.setattr(
        experiment_runner,
        "build_model",
        fake_build_model,
    )

    result = experiment_runner.run_single_experiment(
        dataset=synthetic_dataset,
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
            "n_iter": 50,
        },
        training_config={
            "max_epochs": 3,
            "early_stopping": True,
        },
        model_config={},
        master_seed=42,
        device="cpu",
    )

    final_training = captured["model_config"]["training"]

    assert result.model_name == "tabnet"
    assert result.selection_metric == "accuracy"
    assert result.best_trial_number == 1
    assert 0.0 <= result.test_score <= 1.0
    assert captured["fit"] is True
    assert final_training["max_epochs"] == 2
    assert "early_stopping" not in final_training

def test_run_single_experiment_rejects_empty_tuning_result(
    synthetic_dataset,
    monkeypatch,
):
    empty_result = TuningResult(
        model_name="RandomForest",
        task="classification",
        trials=[],
        best_trial_number=0,
        best_config={},
        selection_metric="accuracy",
        best_validation_score=float("-inf"),
    )

    monkeypatch.setattr(
        experiment_runner,
        "run_baseline_random_search",
        lambda **kwargs: empty_result,
    )

    with pytest.raises(RuntimeError, match="No trials were produced"):
        experiment_runner.run_single_experiment(
            dataset=synthetic_dataset,
            model_name="RandomForest",
            task="classification",
            split_config={
                "test_size": 0.30,
                "classification_stratified": True,
            },
            tuning_config={
                "validation_fraction": 0.1285714286,
                "validation_split_seed": 501,
                "search_seed": 502,
                "n_iter": 50,
            },
            training_config={"max_epochs": 3},
            master_seed=42,
            device="cpu",
        )


def test_run_single_experiment_rejects_all_failed_trials(
    synthetic_dataset,
    monkeypatch,
):
    failed_trial = TrialResult(
        trial_number=1,
        config={},
        status="failed",
        error="Synthetic failure",
    )

    failed_result = TuningResult(
        model_name="RandomForest",
        task="classification",
        trials=[failed_trial],
        best_trial_number=0,
        best_config={},
        selection_metric="accuracy",
        best_validation_score=float("-inf"),
    )

    monkeypatch.setattr(
        experiment_runner,
        "run_baseline_random_search",
        lambda **kwargs: failed_result,
    )

    with pytest.raises(RuntimeError, match="All tuning trials failed"):
        experiment_runner.run_single_experiment(
            dataset=synthetic_dataset,
            model_name="RandomForest",
            task="classification",
            split_config={
                "test_size": 0.30,
                "classification_stratified": True,
            },
            tuning_config={
                "validation_fraction": 0.1285714286,
                "validation_split_seed": 501,
                "search_seed": 502,
                "n_iter": 50,
            },
            training_config={"max_epochs": 3},
            master_seed=42,
            device="cpu",
        )