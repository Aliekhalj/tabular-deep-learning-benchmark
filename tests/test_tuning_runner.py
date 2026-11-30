from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from tabular_benchmark.training.results import TrainingResult
from tabular_benchmark.tuning.runner import run_random_search


@pytest.fixture
def dataset():
    rng = np.random.default_rng(42)

    X_train = pd.DataFrame(
        rng.normal(size=(80, 4)),
        columns=["a", "b", "c", "d"],
    )
    X_val = pd.DataFrame(
        rng.normal(size=(20, 4)),
        columns=["a", "b", "c", "d"],
    )

    y_train = np.array([0, 1] * 40)
    y_val = np.array([0, 1] * 10)

    return X_train, y_train, X_val, y_val


def make_training_result(loss):
    return TrainingResult(
        model=None,
        best_epoch=5,
        best_validation_loss=loss,
        epochs_trained=5,
        history={
            "train_loss": [0.8, 0.6, 0.4, 0.3, 0.2],
            "val_loss": [0.9, 0.7, 0.5, 0.4, loss],
        },
    )


@pytest.mark.parametrize(
    "model_name",
    ["ft_transformer", "tabnet", "MLP"],
)
def test_run_random_search_returns_valid_result(dataset, model_name):
    X_train, y_train, X_val, y_val = dataset

    with (
        patch(
            "tabular_benchmark.tuning.runner._train_trial",
            return_value=make_training_result(0.25),
        ),
        patch(
            "tabular_benchmark.tuning.runner._predict_trial",
            return_value=y_val,
        ),
    ):
        result = run_random_search(
            model_name,
            "classification",
            X_train,
            y_train,
            X_val,
            y_val,
            numerical_features=("a", "b", "c", "d"),
            categorical_features=(),
            n_trials=3,
        )

    assert result.model_name == model_name
    assert result.task == "classification"
    assert result.selection_metric == "accuracy"
    assert len(result.trials) == 3
    assert result.best_trial_number == 1
    assert result.best_validation_score == 1.0
    assert result.trials[0].status == "success"
    assert result.trials[0].best_validation_loss == 0.25

    # Timing information is recorded for the search and every trial.
    assert result.duration_seconds > 0
    for trial in result.trials:
        assert trial.duration_seconds > 0


def test_best_trial_is_selected_by_validation_accuracy(dataset):
    X_train, y_train, X_val, y_val = dataset

    losses = iter([0.1, 0.9, 0.2])
    predictions = iter([
        1 - y_val,
        y_val.copy(),
        np.zeros_like(y_val),
    ])

    with (
        patch(
            "tabular_benchmark.tuning.runner._train_trial",
            side_effect=lambda *args, **kwargs: make_training_result(
                next(losses)
            ),
        ),
        patch(
            "tabular_benchmark.tuning.runner._predict_trial",
            side_effect=lambda *args, **kwargs: next(predictions),
        ),
    ):
        result = run_random_search(
            "ft_transformer",
            "classification",
            X_train,
            y_train,
            X_val,
            y_val,
            numerical_features=("a", "b", "c", "d"),
            categorical_features=(),
            n_trials=3,
        )

    assert result.best_trial_number == 2
    assert result.best_validation_score == 1.0
    assert result.selection_metric == "accuracy"


def test_failed_trial_is_recorded_and_search_continues(dataset):
    X_train, y_train, X_val, y_val = dataset

    outcomes = iter([
        make_training_result(0.4),
        RuntimeError("Simulated training failure"),
        make_training_result(0.2),
    ])

    def fake_train(*args, **kwargs):
        outcome = next(outcomes)

        if isinstance(outcome, Exception):
            raise outcome

        return outcome

    with (
        patch(
            "tabular_benchmark.tuning.runner._train_trial",
            side_effect=fake_train,
        ),
        patch(
            "tabular_benchmark.tuning.runner._predict_trial",
            return_value=y_val,
        ),
    ):
        result = run_random_search(
            "ft_transformer",
            "classification",
            X_train,
            y_train,
            X_val,
            y_val,
            numerical_features=("a", "b", "c", "d"),
            categorical_features=(),
            n_trials=3,
        )

    assert [trial.status for trial in result.trials] == [
        "success",
        "failed",
        "success",
    ]
    assert "Simulated training failure" in result.trials[1].error
    assert result.best_trial_number == 1

    # Failed trials must retain their timing information too.
    assert result.duration_seconds > 0
    for trial in result.trials:
        assert trial.duration_seconds > 0


def test_all_failed_trials_raise_runtime_error(dataset):
    X_train, y_train, X_val, y_val = dataset

    with patch(
        "tabular_benchmark.tuning.runner._train_trial",
        side_effect=RuntimeError("Training failed"),
    ):
        with pytest.raises(RuntimeError, match="All 2 trials failed"):
            run_random_search(
                "ft_transformer",
                "classification",
                X_train,
                y_train,
                X_val,
                y_val,
                numerical_features=("a", "b", "c", "d"),
                categorical_features=(),
                n_trials=2,
            )


def test_regression_target_preprocessing(dataset):
    X_train, _, X_val, _ = dataset

    y_train = np.arange(80, dtype=np.float64)
    y_val = np.arange(20, dtype=np.float64)

    with (
        patch(
            "tabular_benchmark.tuning.runner._train_trial",
            return_value=make_training_result(0.5),
        ) as mocked_train,
        patch(
            "tabular_benchmark.tuning.runner._predict_trial",
            return_value=y_val.astype(np.float32),
        ),
    ):
        run_random_search(
            "ft_transformer",
            "regression",
            X_train,
            y_train,
            X_val,
            y_val,
            numerical_features=("a", "b", "c", "d"),
            categorical_features=(),
            n_trials=1,
        )

    data = mocked_train.call_args.kwargs["data"]

    np.testing.assert_allclose(
        data["y_train"],
        y_train.astype(np.float32),
    )
    np.testing.assert_allclose(
        data["y_val"],
        y_val.astype(np.float32),
    )


@pytest.mark.parametrize(
    ("model_name", "task"),
    [
        ("invalid_model", "classification"),
        ("ft_transformer", "invalid_task"),
    ],
)
def test_invalid_model_or_task_raises(dataset, model_name, task):
    X_train, y_train, X_val, y_val = dataset

    with pytest.raises(ValueError):
        run_random_search(
            model_name,
            task,
            X_train,
            y_train,
            X_val,
            y_val,
            numerical_features=("a", "b", "c", "d"),
            categorical_features=(),
            n_trials=1,
        )


def test_preprocessing_is_fitted_once(dataset, monkeypatch):
    from tabular_benchmark.data.preprocessing import TabularPreprocessor

    X_train, y_train, X_val, y_val = dataset

    original_fit = TabularPreprocessor.fit
    fit_calls = 0

    def counted_fit(self, *args, **kwargs):
        nonlocal fit_calls
        fit_calls += 1
        return original_fit(self, *args, **kwargs)

    monkeypatch.setattr(
        TabularPreprocessor,
        "fit",
        counted_fit,
    )

    with (
        patch(
            "tabular_benchmark.tuning.runner._train_trial",
            return_value=make_training_result(0.3),
        ),
        patch(
            "tabular_benchmark.tuning.runner._predict_trial",
            return_value=y_val,
        ),
    ):
        run_random_search(
            "ft_transformer",
            "classification",
            X_train,
            y_train,
            X_val,
            y_val,
            numerical_features=("a", "b", "c", "d"),
            categorical_features=(),
            n_trials=3,
        )

    assert fit_calls == 1

def test_progress_logging(dataset, caplog):
    import logging

    X_train, y_train, X_val, y_val = dataset

    with (
        caplog.at_level(logging.INFO),
        patch(
            "tabular_benchmark.tuning.runner._train_trial",
            return_value=make_training_result(0.25),
        ),
        patch(
            "tabular_benchmark.tuning.runner._predict_trial",
            return_value=y_val,
        ),
    ):
        result = run_random_search(
            "MLP",
            "classification",
            X_train,
            y_train,
            X_val,
            y_val,
            numerical_features=("a", "b", "c", "d"),
            categorical_features=(),
            n_trials=2,
            dataset_name="test_dataset",
        )

    assert len(result.trials) == 2

    log_text = caplog.text

    assert "Dataset: test_dataset" in log_text
    assert "Model: MLP" in log_text
    assert "Trial: 1/2" in log_text
    assert "Trial: 2/2" in log_text
    assert "Status: success" in log_text
    assert "Elapsed:" in log_text
    assert "Best validation accuracy:" in log_text