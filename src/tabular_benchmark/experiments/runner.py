from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch

from tabular_benchmark.data.preprocessing import TabularPreprocessor
from tabular_benchmark.data.splitting import split_dataset
from tabular_benchmark.evaluation.metrics import (
    get_metric_name,
    score_predictions,
)
from tabular_benchmark.models.baselines import build_baseline_models
from tabular_benchmark.training.factory import build_model
from tabular_benchmark.training.ft_transformer import FTTransformerTrainer
from tabular_benchmark.training.targets import TargetPreprocessor
from tabular_benchmark.tuning.baseline_runner import (
    run_baseline_random_search,
)
from tabular_benchmark.tuning.runner import run_random_search

from sklearn.preprocessing import LabelEncoder

from tabular_benchmark.models.mlp import MLPModel
from tabular_benchmark.training.mlp import MLPTrainer

from time import perf_counter



TREE_MODELS = {"RandomForest", "GBT", "XGBoost"}
BASELINE_MODELS = TREE_MODELS
NEURAL_MODELS = {"ft_transformer", "tabnet", "MLP"}


@dataclass
class ExperimentResult:
    dataset_name: str
    task: str
    model_name: str
    selection_metric: str
    best_validation_score: float
    test_score: float
    best_trial_number: int
    best_config: dict[str, Any]
    tuning_duration_seconds: float
    refit_duration_seconds: float
    tuning_result: Any


def _prepare_neural_features(
    preprocessor: TabularPreprocessor,
    X: pd.DataFrame,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    features = preprocessor.transform_ft_transformer(X)

    X_num = (
        np.asarray(features.X_cont, dtype=np.float32)
        if features.X_cont.shape[1] > 0
        else None
    )
    X_cat = (
        np.asarray(features.X_cat, dtype=np.int64)
        if features.X_cat.shape[1] > 0
        else None
    )

    return X_num, X_cat


def _prepare_tabnet_features(
    preprocessor: TabularPreprocessor,
    X: pd.DataFrame,
):
    return preprocessor.transform_tabnet(X)

def _synchronize_device(device: str) -> None:
    """Wait for pending CUDA operations when using a CUDA device."""
    if device in {"auto", "cuda"} and torch.cuda.is_available():
        torch.cuda.synchronize()

def run_single_experiment(
    *,
    dataset: Any,
    model_name: str,
    task: str,
    split_config: dict[str, Any],
    tuning_config: dict[str, Any],
    training_config: dict[str, Any],
    model_config: dict[str, Any] | None = None,
    master_seed: int = 42,
    device: str = "auto",
    n_jobs: int = -1,
) -> ExperimentResult:
    """Tune, refit, and evaluate one model on one dataset."""

    if model_name not in BASELINE_MODELS | NEURAL_MODELS:
        raise ValueError(f"Unsupported model: {model_name}")

    if task not in {"classification", "regression"}:
        raise ValueError(f"Unsupported task: {task}")

    model_config = model_config or {}

    if device not in {"auto", "cpu", "cuda"}:
        raise ValueError("device must be 'auto', 'cpu', or 'cuda'.")

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")

    xgboost_device = (
        "cuda"
        if device == "cuda"
        or (device == "auto" and torch.cuda.is_available())
        else "cpu"
    )

    # 1. Split the dataset into train, validation, and held-out test sets.
    split = split_dataset(
        dataset.X,
        dataset.y,
        task=task,
        test_size=split_config["test_size"],
        validation_fraction=tuning_config["validation_fraction"],
        master_seed=master_seed,
        validation_seed=tuning_config["validation_split_seed"],
        classification_stratified=split_config[
            "classification_stratified"
        ],
    )

    X_train = split.X_train
    X_val = split.X_val
    X_test = split.X_test

    y_train = split.y_train
    y_val = split.y_val
    y_test = split.y_test

    # Preprocessor expects tuples; neural tuning expects lists.
    numerical_features: tuple[str, ...] = tuple(
        dataset.numerical_features
    )
    categorical_features: tuple[str, ...] = tuple(
        dataset.categorical_features
    )

    n_trials = tuning_config["n_iter"]
    search_seed = tuning_config["search_seed"]

    # 3. Run hyperparameter search using train and validation only.
    _synchronize_device(device)
    tuning_start = perf_counter()
    if model_name in BASELINE_MODELS:
        tuning_result = run_baseline_random_search(
            dataset_name=dataset.name,
            model_name=model_name,
            task=task,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            n_trials=n_trials,
            seed=search_seed,
            estimator_seed=master_seed,
            n_jobs=n_jobs,
            device=xgboost_device,
        )
    else:
        tuning_result = run_random_search(
            dataset_name=dataset.name,
            model_name=model_name,
            task=task,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            numerical_features=list(numerical_features),
            categorical_features=list(categorical_features),
            n_trials=n_trials,
            seed=search_seed,
            estimator_seed=master_seed,
            global_training_config=training_config,
            device=device,
        )
    _synchronize_device(device)
    tuning_duration_seconds = perf_counter() - tuning_start

    if not tuning_result.trials:
        raise RuntimeError(f"No trials were produced for {model_name}.")

    successful_trials = [
        trial
        for trial in tuning_result.trials
        if trial.status == "success"
    ]

    if not successful_trials:
        raise RuntimeError(
            f"All tuning trials failed for {dataset.name}/{model_name}."
        )

    best_trial = next(
        (
            trial
            for trial in successful_trials
            if trial.trial_number == tuning_result.best_trial_number
        ),
        None,
    )

    if best_trial is None:
        raise RuntimeError("The selected best trial was not successful.")

    # 4. Refit preprocessing on the complete development partition.
    # development partition.

    _synchronize_device(device)
    refit_start = perf_counter()

    X_dev = pd.concat([X_train, X_val], axis=0)
    y_dev = pd.concat([y_train, y_val], axis=0)

    y_test_for_scoring = y_test

    if model_name in NEURAL_MODELS:
        preprocessor = TabularPreprocessor()
        preprocessor.fit(
            X_dev,
            numerical_features=numerical_features,
            categorical_features=categorical_features,
        )

        target_preprocessor = TargetPreprocessor(task=task)

        y_dev_array = np.asarray(y_dev)
        y_test_array = np.asarray(y_test)

        target_preprocessor.fit(y_dev_array)

        y_dev_encoded = np.asarray(
            target_preprocessor.transform(y_dev_array)
        )
        y_test_for_scoring = np.asarray(
            target_preprocessor.transform(y_test_array)
        )

        if model_name == "MLP":
            dev_num, dev_cat = _prepare_neural_features(
                preprocessor,
                X_dev,
            )
            test_num, test_cat = _prepare_neural_features(
                preprocessor,
                X_test,
            )

            feature_info = preprocessor.transform_ft_transformer(X_dev)
            cat_cardinalities = list(feature_info.cat_cardinalities)

            if best_trial.best_epoch is None:
                raise RuntimeError(
                    "The selected MLP trial has no best_epoch."
                )

            selected_config = tuning_result.best_config

            final_training_config = {
                **training_config,
                **selected_config["training"],
                "max_epochs": best_trial.best_epoch,
                "early_stopping": False,
                "seed": master_seed,
            }

            output_dim = (
                len(np.unique(y_dev_encoded))
                if task == "classification"
                else 1
            )

            model = MLPModel(
                n_cont_features=(
                    0 if dev_num is None else dev_num.shape[1]
                ),
                cat_cardinalities=cat_cardinalities,
                task=task,
                output_dim=output_dim,
                architecture=selected_config["architecture"],
            )

            trainer = MLPTrainer(
                model=model,
                task=task,
                training_config=final_training_config,
                device=device,
            )

            trainer.fit_fixed_epochs(
                X_train_num=dev_num,
                X_train_cat=dev_cat,
                y_train=y_dev_encoded,
            )

            model.eval()
            model_device = next(model.parameters()).device

            with torch.no_grad():
                predictions = model(
                    None
                    if test_num is None
                    else torch.as_tensor(
                        test_num,
                        dtype=torch.float32,
                        device=model_device,
                    ),
                    None
                    if test_cat is None
                    else torch.as_tensor(
                        test_cat,
                        dtype=torch.long,
                        device=model_device,
                    ),
                )

                if task == "classification":
                    y_pred = predictions.argmax(
                        dim=1
                    ).cpu().numpy()
                else:
                    y_pred = predictions.reshape(
                        -1
                    ).cpu().numpy()

        elif model_name == "ft_transformer":
            dev_num, dev_cat = _prepare_neural_features(
                preprocessor,
                X_dev,
            )
            test_num, test_cat = _prepare_neural_features(
                preprocessor,
                X_test,
            )

            cat_cardinalities = tuple(
                preprocessor.transform_ft_transformer(
                    X_dev
                ).cat_cardinalities
            )

            if best_trial.best_epoch is None:
                raise RuntimeError(
                    "The selected FT-Transformer trial has no best_epoch."
                )

            selected_config = tuning_result.best_config

            final_training_config = {
                **training_config,
                **selected_config["training"],
                "max_epochs": best_trial.best_epoch,
                "early_stopping": False,
                "seed": master_seed,
            }

            output_dim = (
                len(np.unique(y_dev_encoded))
                if task == "classification"
                else 1
            )

            model = build_model(
                "ft_transformer",
                task,
                n_cont_features=(
                    0 if dev_num is None else dev_num.shape[1]
                ),
                cat_cardinalities=cat_cardinalities,
                cat_idxs=(),
                cat_dims=(),
                output_dim=output_dim,
                model_config={
                    "architecture": selected_config["architecture"],
                    "training": final_training_config,
                },
                seed=master_seed,
                device_name=device,
            )

            trainer = FTTransformerTrainer(
                model=model,
                task=task,
                training_config=final_training_config,
                device=device,
            )

            trainer.fit_fixed_epochs(
                X_train_num=(
                    None
                    if dev_num is None
                    else torch.as_tensor(dev_num)
                ),
                X_train_cat=(
                    None
                    if dev_cat is None
                    else torch.as_tensor(
                        dev_cat,
                        dtype=torch.long,
                    )
                ),
                y_train=y_dev_encoded,
            )

            model.eval()
            model_device = next(model.parameters()).device

            with torch.no_grad():
                predictions = model(
                    None
                    if test_num is None
                    else torch.as_tensor(
                        test_num,
                        dtype=torch.float32,
                        device=model_device,
                    ),
                    None
                    if test_cat is None
                    else torch.as_tensor(
                        test_cat,
                        dtype=torch.long,
                        device=model_device,
                    ),
                )

                if task == "classification":
                    y_pred = predictions.argmax(
                        dim=1
                    ).cpu().numpy()
                else:
                    y_pred = predictions.reshape(
                        -1
                    ).cpu().numpy()

        else:
            dev_features = _prepare_tabnet_features(
                preprocessor,
                X_dev,
            )
            test_features = _prepare_tabnet_features(
                preprocessor,
                X_test,
            )

            if best_trial.best_epoch is None:
                raise RuntimeError(
                    "The selected TabNet trial has no best_epoch."
                )

            selected_config = tuning_result.best_config

            final_training_config = {
                **training_config,
                **selected_config["training"],
                "max_epochs": best_trial.best_epoch,
            }
            final_training_config.pop("early_stopping", None)

            model = build_model(
                "tabnet",
                task,
                n_cont_features=0,
                cat_cardinalities=(),
                cat_idxs=tuple(dev_features.cat_idxs),
                cat_dims=tuple(dev_features.cat_dims),
                output_dim=(
                    len(np.unique(y_dev_encoded))
                    if task == "classification"
                    else 1
                ),
                model_config={
                    "architecture": selected_config["architecture"],
                    "training": final_training_config,
                },
                seed=master_seed,
                device_name=device,
            )

            model.fit(
                dev_features.X,
                y_dev_encoded,
            )
            y_pred = model.predict(test_features.X)

    else:
        # 5. Refit baseline models on the complete development partition.
        models = build_baseline_models(
            task=task,
            seed=master_seed,
            n_jobs=n_jobs,
            device=xgboost_device,
        )

        model = models[model_name]
        model.set_params(**tuning_result.best_config)

        if model_name == "XGBoost" and task == "classification":
            label_encoder = LabelEncoder()
            y_dev_encoded = label_encoder.fit_transform(y_dev)

            model.fit(X_dev, y_dev_encoded)
            y_pred = label_encoder.inverse_transform(
                model.predict(X_test).astype(int)
            )
        else:
            model.fit(X_dev, y_dev)
            y_pred = model.predict(X_test)

    _synchronize_device(device)
    refit_duration_seconds = perf_counter() - refit_start

    # 6. Evaluate exactly once on the held-out test partition.
    test_score = score_predictions(
        y_test_for_scoring,
        y_pred,
        task,
    )

    return ExperimentResult(
        dataset_name=dataset.name,
        task=task,
        model_name=model_name,
        selection_metric=get_metric_name(task),
        best_validation_score=tuning_result.best_validation_score,
        test_score=float(test_score),
        best_trial_number=tuning_result.best_trial_number,
        best_config=tuning_result.best_config,
        tuning_duration_seconds=tuning_duration_seconds,
        refit_duration_seconds=refit_duration_seconds,
        tuning_result=tuning_result,
    )
