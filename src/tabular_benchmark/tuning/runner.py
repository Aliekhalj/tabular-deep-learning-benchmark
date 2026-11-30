from copy import deepcopy
import random
from typing import Any

import numpy as np
import torch

import logging

from tabular_benchmark.data.preprocessing import TabularPreprocessor
from tabular_benchmark.evaluation.metrics import (
    get_metric_name,
    score_predictions,
)
from tabular_benchmark.training.factory import build_model
from tabular_benchmark.training.ft_transformer import FTTransformerTrainer
from tabular_benchmark.training.tabnet import TabNetTrainer
from tabular_benchmark.training.targets import TargetPreprocessor
from tabular_benchmark.tuning.results import TrialResult, TuningResult
from tabular_benchmark.tuning.search_spaces import (
    sample_ft_transformer_configs,
    sample_tabnet_configs,
    sample_mlp_configs,
)
from tabular_benchmark.models.mlp import MLPModel
from tabular_benchmark.training.mlp import MLPTrainer

from time import perf_counter

logger = logging.getLogger(__name__)

def _set_seed(seed: int) -> None:
    """Set random seeds across supported libraries."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def _prepare_data(
    X_train,
    y_train,
    X_val,
    y_val,
    *,
    numerical_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
    task: str,
) -> dict[str, Any]:
    """Fit preprocessing on training data and transform both partitions."""
    if numerical_features is None:
        numerical_features = list(
            X_train.select_dtypes(include="number").columns
        )

    if categorical_features is None:
        categorical_features = [
            column
            for column in X_train.columns
            if column not in numerical_features
        ]

    feature_preprocessor = TabularPreprocessor()

    feature_preprocessor.fit(
        X_train,
        numerical_features=tuple(numerical_features),
        categorical_features=tuple(categorical_features),
    )


    train_ft = feature_preprocessor.transform_ft_transformer(X_train)
    val_ft = feature_preprocessor.transform_ft_transformer(X_val)

    train_tabnet = feature_preprocessor.transform_tabnet(X_train)
    val_tabnet = feature_preprocessor.transform_tabnet(X_val)

    target_preprocessor = TargetPreprocessor(task=task)
    target_preprocessor.fit(y_train)

    y_train_processed = target_preprocessor.transform(y_train)
    y_val_processed = target_preprocessor.transform(y_val)

    return {
        "ft_train": train_ft,
        "ft_val": val_ft,
        "tabnet_train": train_tabnet,
        "tabnet_val": val_tabnet,
        "y_train": y_train_processed,
        "y_val": y_val_processed,
        "target_preprocessor": target_preprocessor,
        "feature_preprocessor": feature_preprocessor,
    }



def _build_training_config(
    model_name: str,
    trial_config: dict[str, Any],
    global_training_config: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Merge global training settings with trial-specific settings."""
    training_config = deepcopy(global_training_config)
    training_config.update(deepcopy(trial_config.get("training", {})))
    training_config["seed"] = seed

    if model_name == "tabnet":
        training_config.pop("early_stopping", None)

    return training_config



def _train_trial(
    model_name: str,
    task: str,
    trial_config: dict[str, Any],
    data: dict[str, Any],
    *,
    seed: int,
    global_training_config: dict[str, Any],
    device: str,
):
    """Construct and train one neural model configuration."""
    if model_name == "MLP":
        train_features = data["ft_train"]
        val_features = data["ft_val"]

        n_cont_features = train_features.X_cont.shape[1]
        cat_cardinalities = list(train_features.cat_cardinalities)

        output_dim = (
            len(np.unique(data["y_train"]))
            if task == "classification"
            else 1
        )

        model = MLPModel(
            n_cont_features=n_cont_features,
            cat_cardinalities=cat_cardinalities,
            task=task,
            output_dim=output_dim,
            architecture=trial_config["architecture"],
        )

        training_config = _build_training_config(
            model_name,
            trial_config,
            global_training_config,
            seed,
        )

        trainer = MLPTrainer(
            model=model,
            task=task,
            training_config=training_config,
            device=device,
        )

        return trainer.fit(
            X_train_num=train_features.X_cont,
            X_train_cat=train_features.X_cat,
            y_train=data["y_train"],
            X_val_num=val_features.X_cont,
            X_val_cat=val_features.X_cat,
            y_val=data["y_val"],
        )
    if model_name == "ft_transformer":
        train_features = data["ft_train"]
        val_features = data["ft_val"]

        n_cont_features = train_features.X_cont.shape[1]
        cat_cardinalities = tuple(train_features.cat_cardinalities)

        output_dim = (
            len(np.unique(data["y_train"]))
            if task == "classification"
            else 1
        )

        model_config = {
            "architecture": trial_config["architecture"],
            "training": trial_config["training"],
        }

        model = build_model(
            model_name=model_name,
            task=task,
            n_cont_features=n_cont_features,
            cat_cardinalities=cat_cardinalities,
            cat_idxs=(),
            cat_dims=(),
            output_dim=output_dim,
            model_config=model_config,
            seed=seed,
            device_name=device,
        )

        training_config = _build_training_config(
            model_name,
            trial_config,
            global_training_config,
            seed,
        )

        trainer = FTTransformerTrainer(
            model=model,
            task=task,
            training_config=training_config,
            device=device,
        )

        return trainer.fit(
            X_train_num=train_features.X_cont,
            X_train_cat=train_features.X_cat,
            y_train=data["y_train"],
            X_val_num=val_features.X_cont,
            X_val_cat=val_features.X_cat,
            y_val=data["y_val"],
        )

    if model_name == "tabnet":
        train_features = data["tabnet_train"]
        val_features = data["tabnet_val"]

        tabnet_training_config = dict(trial_config["training"])
        tabnet_training_config["max_epochs"] = global_training_config.get(
            "max_epochs", 300
        )

        model_config = {
            "architecture": trial_config["architecture"],
            "training": tabnet_training_config,
        }

        model = build_model(
            model_name=model_name,
            task=task,
            n_cont_features=0,
            cat_cardinalities=(),
            cat_idxs=tuple(train_features.cat_idxs),
            cat_dims=tuple(train_features.cat_dims),
            output_dim=(
                len(np.unique(data["y_train"]))
                if task == "classification"
                else 1
            ),
            model_config=model_config,
            seed=seed,
            device_name=device,
        )

        trainer = TabNetTrainer(model=model)

        return trainer.fit(
            X_train=train_features.X,
            y_train=data["y_train"],
            X_val=val_features.X,
            y_val=data["y_val"],
        )

    raise ValueError(f"Unsupported neural model: {model_name!r}")



def _predict_trial(
    model_name: str,
    model: Any,
    data: dict[str, Any],
    task: str,
    *,
    batch_size: int = 256,
) -> np.ndarray:
    """Generate validation predictions using the correct representation."""
    if model_name in {"ft_transformer", "MLP"}:
        features = data["ft_val"]

        X_cont = features.X_cont
        X_cat = features.X_cat

        device = next(model.parameters()).device
        model.eval()

        predictions = []

        with torch.inference_mode():
            for start in range(0, len(X_cont), batch_size):
                end = start + batch_size

                x_num = None
                if X_cont.shape[1] > 0:
                    x_num = torch.as_tensor(
                        X_cont[start:end],
                        dtype=torch.float32,
                        device=device,
                    )

                x_cat = None
                if X_cat.shape[1] > 0:
                    x_cat = torch.as_tensor(
                        X_cat[start:end],
                        dtype=torch.long,
                        device=device,
                    )

                outputs = model(x_num, x_cat)

                if task == "classification":
                    batch_predictions = outputs.argmax(dim=1)
                else:
                    batch_predictions = outputs.reshape(-1)

                predictions.append(
                    batch_predictions.cpu().numpy()
                )

        return np.concatenate(predictions)

    if model_name == "tabnet":
        features = data["tabnet_val"]
        return np.asarray(model.predict(features.X)).reshape(-1)

    raise ValueError(f"Unsupported neural model: {model_name!r}")


def run_random_search(
    model_name: str,
    task: str,
    X_train,
    y_train,
    X_val,
    y_val,
    *,
    dataset_name: str = "unknown",
    numerical_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
    n_trials: int = 50,
    seed: int = 502,
    estimator_seed: int = 42,
    global_training_config: dict[str, Any] | None = None,
    device: str = "auto",
) -> TuningResult:
    """Run random hyperparameter search for FT-Transformer or TabNet or MLP.

    Hyperparameters are selected by validation Accuracy or R².
    Neural-network early stopping continues to use validation loss.

    Test data is deliberately not accepted.
    """

    search_start = perf_counter()

    if model_name not in {"ft_transformer", "tabnet", "MLP"}:
        raise ValueError(
            "model_name must be 'ft_transformer', 'tabnet', or 'MLP'."
        )

    if task not in {"classification", "regression"}:
        raise ValueError(
            "task must be either 'classification' or 'regression'."
        )

    if not isinstance(n_trials, int) or n_trials < 1:
        raise ValueError("n_trials must be a positive integer.")

    if global_training_config is None:
        global_training_config = {
            "max_epochs": 300,
            "early_stopping": True,
        }

    if model_name == "MLP":
        configs = sample_mlp_configs(
            n_trials=n_trials,
            seed=seed,
        )
    elif model_name == "ft_transformer":
        configs = sample_ft_transformer_configs(
            n_trials=n_trials,
            seed=seed,
        )
    else:
        configs = sample_tabnet_configs(
            n_trials=n_trials,
            seed=seed,
        )

    data = _prepare_data(
        X_train,
        y_train,
        X_val,
        y_val,
        numerical_features=numerical_features,
        categorical_features=categorical_features,
        task=task,
    )

    selection_metric = get_metric_name(task)

    trial_results: list[TrialResult] = []

    best_trial_number = None
    best_config = None
    best_validation_score = float("-inf")

    for trial_number, trial_config in enumerate(configs, start=1):
        trial_seed = estimator_seed + trial_number
        _set_seed(trial_seed)

        trial_result = TrialResult(
            trial_number=trial_number,
            config=deepcopy(trial_config),
            status="failed",
        )

        training_result = None
        trial_start = perf_counter()
        try:
            training_result = _train_trial(
                model_name=model_name,
                task=task,
                trial_config=trial_config,
                data=data,
                seed=trial_seed,
                global_training_config=global_training_config,
                device=device,
            )

            predictions = _predict_trial(
                model_name,
                training_result.model,
                data,
                task,
            )

            validation_score = score_predictions(
                y_true=data["y_val"],
                y_pred=predictions,
                task=task,
            )

            if not np.isfinite(validation_score):
                raise ValueError(
                    "Validation metric returned a non-finite score."
                )

            trial_result.status = "success"
            trial_result.best_epoch = training_result.best_epoch
            trial_result.best_validation_loss = (
                training_result.best_validation_loss
            )
            trial_result.epochs_trained = training_result.epochs_trained
            trial_result.history = deepcopy(training_result.history)
            trial_result.validation_score = float(validation_score)

            if validation_score > best_validation_score:
                best_validation_score = float(validation_score)
                best_trial_number = trial_number
                best_config = deepcopy(trial_config)

        except Exception as exc:
            trial_result.error = f"{type(exc).__name__}: {exc}"

        finally:
            trial_result.duration_seconds = (
                perf_counter() - trial_start
            )
            training_result = None

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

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
            n_trials,
            trial_result.status,
            trial_result.duration_seconds,
            selection_metric,
            best_score_text,
        )

    successful_trials = [
        trial
        for trial in trial_results
        if trial.status == "success"
    ]

    if not successful_trials:
        errors = [
            f"Trial {trial.trial_number}: {trial.error}"
            for trial in trial_results
        ]

        raise RuntimeError(
            f"All {n_trials} trials failed for {model_name} ({task}).\n"
            + "\n".join(errors)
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
        duration_seconds=perf_counter() - search_start,
    )
