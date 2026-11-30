from copy import deepcopy
from typing import Any
from sklearn.preprocessing import LabelEncoder


import logging
from time import perf_counter

logger = logging.getLogger(__name__)

import numpy as np

from tabular_benchmark.evaluation.metrics import (
    get_metric_name,
    score_predictions,
)
from tabular_benchmark.models.baselines import build_baseline_models
from tabular_benchmark.tuning.results import TrialResult, TuningResult
from tabular_benchmark.tuning.search_spaces import sample_baseline_configs


def _prepare_features(
    X: Any,
    name: str,
) -> np.ndarray:
    """Validate and convert a feature matrix."""
    X = np.asarray(X)

    if X.ndim != 2:
        raise ValueError(f"{name} must be a two-dimensional matrix.")

    if X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError(f"{name} must not be empty.")

    try:
        X = X.astype(np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain numeric features.") from exc

    if not np.isfinite(X).all():
        raise ValueError(f"{name} must contain only finite values.")

    return X


def _prepare_targets(
    y: Any,
    name: str,
) -> np.ndarray:
    """Validate and convert a one-dimensional target array."""
    y = np.asarray(y)

    if y.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional.")

    if y.size == 0:
        raise ValueError(f"{name} must not be empty.")

    if np.asarray(y).dtype.kind in {"f", "i", "u"}:
        if not np.isfinite(y).all():
            raise ValueError(f"{name} must contain only finite values.")

    return y


def _validate_classification_targets(
    y_train: np.ndarray,
    y_val: np.ndarray,
) -> None:
    """Validate classification labels across training and validation."""
    train_classes = np.unique(y_train)
    val_classes = np.unique(y_val)

    if len(train_classes) < 2:
        raise ValueError("Classification training data needs at least two classes.")

    unseen = np.setdiff1d(val_classes, train_classes)

    if unseen.size:
        raise ValueError(
            "Validation data contains classes absent from training data."
        )


def run_baseline_random_search(
    model_name: str,
    task: str,
    X_train: Any,
    y_train: Any,
    X_val: Any,
    y_val: Any,
    *,
    dataset_name: str = "unknown",
    n_trials: int = 50,
    seed: int = 502,
    estimator_seed: int = 42,
    n_jobs: int = -1,
    device: str = "cpu",
) -> TuningResult:
    """Run random hyperparameter search for one baseline model.

    Tree-based models use the original feature matrices.

    The test partition is deliberately not accepted by this function.
    """
    supported_models = {
        "RandomForest",
        "GBT",
        "XGBoost",
    }

    if model_name not in supported_models:
        raise ValueError(
            f"Unsupported baseline model: {model_name!r}."
        )

    if task not in {"classification", "regression"}:
        raise ValueError(
            "task must be either 'classification' or 'regression'."
        )

    if not isinstance(n_trials, int) or n_trials < 1:
        raise ValueError("n_trials must be a positive integer.")

    X_train = _prepare_features(X_train, "X_train")
    X_val = _prepare_features(X_val, "X_val")
    y_train = _prepare_targets(y_train, "y_train")
    y_val = _prepare_targets(y_val, "y_val")

    if X_train.shape[1] != X_val.shape[1]:
        raise ValueError(
            "Training and validation data must have the same number of features."
        )

    if X_train.shape[0] != y_train.shape[0]:
        raise ValueError("X_train and y_train must have the same number of rows.")

    if X_val.shape[0] != y_val.shape[0]:
        raise ValueError("X_val and y_val must have the same number of rows.")

    if task == "classification":
        _validate_classification_targets(y_train, y_val)

    y_train_model = y_train
    y_val_model = y_val

    X_train_model = X_train
    X_val_model = X_val

    if model_name == "XGBoost" and task == "classification":
        label_encoder = LabelEncoder()
        y_train_model = label_encoder.fit_transform(y_train)
        y_val_model = label_encoder.transform(y_val)

    selection_metric = get_metric_name(task)

    configs = sample_baseline_configs(
        model_name=model_name,
        task=task,
        n_trials=n_trials,
        seed=seed,
    )

    models = build_baseline_models(
        task=task,
        seed=estimator_seed,
        n_jobs=n_jobs,
        device=device,
    )

    trial_results: list[TrialResult] = []

    best_trial_number: int | None = None
    best_config: dict[str, Any] | None = None
    best_validation_score = float("-inf")

    for trial_number, config in enumerate(configs, start=1):
        trial_result = TrialResult(
            trial_number=trial_number,
            config=deepcopy(config),
            status="failed",
        )

        trial_start = perf_counter()

        try:
            model = deepcopy(models[model_name])

            if config:
                model.set_params(**config)

            model.fit(X_train_model, y_train_model)

            predictions = model.predict(X_val_model)

            validation_score = score_predictions(
                y_true=y_val_model,
                y_pred=predictions,
                task=task,
            )

            if not np.isfinite(validation_score):
                raise ValueError(
                    "Validation metric returned a non-finite score."
                )

            trial_result.status = "success"
            trial_result.validation_score = float(validation_score)

            if validation_score > best_validation_score:
                best_validation_score = float(validation_score)
                best_trial_number = trial_number
                best_config = deepcopy(config)

        except Exception as exc:
            trial_result.error = f"{type(exc).__name__}: {exc}"

        finally:
            trial_result.duration_seconds = (
                perf_counter() - trial_start
            )

        trial_results.append(trial_result)

        best_score_text = (
            f"{best_validation_score:.5f}"
            if best_trial_number is not None
            else "N/A"
        )

        logger.info(
            (
                "Dataset: %s | Model: %s | Trial: %d/%d | "
                "Status: %s | Elapsed: %.2fs | "
                "Best validation %s: %s"
            ),
            dataset_name,
            model_name,
            trial_number,
            len(configs),
            trial_result.status,
            trial_result.duration_seconds,
            selection_metric,
            best_score_text,
        )

    successful_trials = [
        trial for trial in trial_results
        if trial.status == "success"
    ]

    if not successful_trials:
        errors = [
            f"Trial {trial.trial_number}: {trial.error}"
            for trial in trial_results
        ]

        raise RuntimeError(
            f"All {n_trials} trials failed for {model_name} "
            f"({task}).\n" + "\n".join(errors)
        )

    assert best_trial_number is not None
    assert best_config is not None

    return TuningResult(
        model_name=model_name,
        task=task,
        trials=trial_results,
        best_trial_number=best_trial_number,
        best_config=best_config,
        selection_metric=selection_metric,
        best_validation_score=best_validation_score,
    )
