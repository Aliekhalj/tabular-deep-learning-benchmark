import numpy as np
import pytest

from tabular_benchmark.tuning import baseline_runner

class DummyEstimator:
    def __init__(self, constant=0):
        self.constant = constant
        self.n_features_seen = None

    def set_params(self, **params):
        valid_params = {"constant"}

        for key, value in params.items():
            if key not in valid_params:
                raise ValueError(
                    f"Invalid parameter {key!r} for DummyEstimator."
                )
            setattr(self, key, value)

        return self

    def fit(self, X, y):
        self.n_features_seen = X.shape[1]
        return self

    def predict(self, X):
        return np.full(X.shape[0], self.constant)


def install_fake_dependencies(monkeypatch, configs=None):
    if configs is None:
        configs = [{}, {"constant": 1}]

    monkeypatch.setattr(
        baseline_runner,
        "sample_baseline_configs",
        lambda **kwargs: configs,
    )

    monkeypatch.setattr(
        baseline_runner,
        "build_baseline_models",
        lambda **kwargs: {
            "RandomForest": DummyEstimator(),
            "GBT": DummyEstimator(),
            "XGBoost": DummyEstimator(),
            "MLP": DummyEstimator(),
        },
    )


@pytest.fixture
def classification_data():
    X_train = np.arange(40, dtype=np.float32).reshape(20, 2)
    y_train = np.array([0, 1] * 10)

    X_val = np.arange(20, dtype=np.float32).reshape(10, 2)
    y_val = np.array([1] * 10)

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
    }


def test_classification_search_selects_highest_accuracy(
    monkeypatch,
    classification_data,
):
    install_fake_dependencies(monkeypatch)

    result = baseline_runner.run_baseline_random_search(
        model_name="RandomForest",
        task="classification",
        **{
            key: classification_data[key]
            for key in ("X_train", "y_train", "X_val", "y_val")
        },
        n_trials=2,
    )

    assert result.selection_metric == "accuracy"
    assert result.best_validation_score == 1.0
    assert result.best_trial_number == 2
    assert result.best_config == {"constant": 1}


def test_result_contains_all_trial_results(
    monkeypatch,
    classification_data,
):
    install_fake_dependencies(monkeypatch)

    result = baseline_runner.run_baseline_random_search(
        model_name="RandomForest",
        task="classification",
        **{
            key: classification_data[key]
            for key in ("X_train", "y_train", "X_val", "y_val")
        },
        n_trials=2,
    )

    assert len(result.trials) == 2
    assert all(trial.status == "success" for trial in result.trials)
    assert all(
        trial.validation_score is not None
        for trial in result.trials
    )


def test_tree_models_use_original_features(
    monkeypatch,
    classification_data,
):
    install_fake_dependencies(monkeypatch)

    result = baseline_runner.run_baseline_random_search(
        model_name="RandomForest",
        task="classification",
        **{
            key: classification_data[key]
            for key in ("X_train", "y_train", "X_val", "y_val")
        },
        n_trials=2,
    )

    assert result.best_validation_score == 1.0


def test_failed_trial_does_not_stop_search(
    monkeypatch,
    classification_data,
):
    install_fake_dependencies(
        monkeypatch,
        configs=[
            {"invalid_parameter": 1},
            {"constant": 1},
        ],
    )

    result = baseline_runner.run_baseline_random_search(
        model_name="RandomForest",
        task="classification",
        **{
            key: classification_data[key]
            for key in ("X_train", "y_train", "X_val", "y_val")
        },
        n_trials=2,
    )

    assert result.trials[0].status == "failed"
    assert result.trials[0].error is not None
    assert result.trials[1].status == "success"
    assert result.best_trial_number == 2


def test_all_failed_trials_raise_error(
    monkeypatch,
    classification_data,
):
    install_fake_dependencies(
        monkeypatch,
        configs=[
            {"invalid_parameter": 1},
            {"another_invalid_parameter": 2},
        ],
    )

    with pytest.raises(RuntimeError, match="All 2 trials failed"):
        baseline_runner.run_baseline_random_search(
            model_name="RandomForest",
            task="classification",
            **{
                key: classification_data[key]
                for key in ("X_train", "y_train", "X_val", "y_val")
            },
            n_trials=2,
        )


@pytest.mark.parametrize(
    ("model_name", "task"),
    [
        ("invalid", "classification"),
        ("RandomForest", "invalid"),
    ],
)
def test_rejects_invalid_model_or_task(
    model_name,
    task,
    classification_data,
):
    with pytest.raises(ValueError):
        baseline_runner.run_baseline_random_search(
            model_name=model_name,
            task=task,
            **{
                key: classification_data[key]
                for key in ("X_train", "y_train", "X_val", "y_val")
            },
        )


def test_rejects_mismatched_feature_dimensions(
    monkeypatch,
    classification_data,
):
    install_fake_dependencies(monkeypatch)

    X_val = np.zeros((10, 3), dtype=np.float32)

    with pytest.raises(ValueError, match="same number of features"):
        baseline_runner.run_baseline_random_search(
            model_name="RandomForest",
            task="classification",
            X_train=classification_data["X_train"],
            y_train=classification_data["y_train"],
            X_val=X_val,
            y_val=classification_data["y_val"],
        )


def test_rejects_non_finite_features(
    monkeypatch,
    classification_data,
):
    install_fake_dependencies(monkeypatch)

    X_train = classification_data["X_train"].copy()
    X_train[0, 0] = np.nan

    with pytest.raises(ValueError, match="finite"):
        baseline_runner.run_baseline_random_search(
            model_name="RandomForest",
            task="classification",
            X_train=X_train,
            y_train=classification_data["y_train"],
            X_val=classification_data["X_val"],
            y_val=classification_data["y_val"],
        )


def test_rejects_mismatched_target_lengths(
    monkeypatch,
    classification_data,
):
    install_fake_dependencies(monkeypatch)

    with pytest.raises(ValueError, match="same number of rows"):
        baseline_runner.run_baseline_random_search(
            model_name="RandomForest",
            task="classification",
            X_train=classification_data["X_train"],
            y_train=classification_data["y_train"][:-1],
            X_val=classification_data["X_val"],
            y_val=classification_data["y_val"],
        )

def test_progress_logging(
    monkeypatch,
    classification_data,
    caplog,
):
    import logging

    install_fake_dependencies(monkeypatch)

    with caplog.at_level(logging.INFO):
        result = baseline_runner.run_baseline_random_search(
            model_name="RandomForest",
            task="classification",
            **classification_data,
            dataset_name="test_dataset",
            n_trials=2,
        )

    assert len(result.trials) == 2

    log_text = caplog.text

    assert "Dataset: test_dataset" in log_text
    assert "Model: RandomForest" in log_text
    assert "Trial: 1/2" in log_text
    assert "Trial: 2/2" in log_text
    assert "Status: success" in log_text
    assert "Elapsed:" in log_text
    assert "Best validation accuracy:" in log_text
