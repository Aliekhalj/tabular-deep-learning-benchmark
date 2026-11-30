
from typing import Any

import numpy as np
import torch
from pytorch_tabnet.tab_model import TabNetClassifier, TabNetRegressor


class TabNetModel:
    """Task-specific wrapper around the pytorch-tabnet estimators."""

    def __init__(
        self,
        *,
        task: str,
        cat_idxs: list[int] | None = None,
        cat_dims: list[int] | None = None,
        architecture: dict[str, Any] | None = None,
        training: dict[str, Any] | None = None,
        seed: int = 42,
        device_name: str = "auto",
    ) -> None:
        if task not in {"classification", "regression"}:
            raise ValueError(
                "task must be either 'classification' or 'regression'"
            )

        self.task = task
        self.cat_idxs = [] if cat_idxs is None else list(cat_idxs)
        self.cat_dims = [] if cat_dims is None else list(cat_dims)

        if len(self.cat_idxs) != len(self.cat_dims):
            raise ValueError(
                "cat_idxs and cat_dims must have the same length"
            )

        if len(set(self.cat_idxs)) != len(self.cat_idxs):
            raise ValueError("cat_idxs cannot contain duplicates")

        if any(index < 0 for index in self.cat_idxs):
            raise ValueError("Categorical indices cannot be negative")

        if any(dimension < 2 for dimension in self.cat_dims):
            raise ValueError("Categorical dimensions must be at least 2")

        self.architecture = (
            {} if architecture is None else architecture.copy()
        )
        self.training = {} if training is None else training.copy()

        self.seed = seed
        self.device_name = device_name

        self.estimator = None
        self.n_features: int | None = None

    def _validate_categorical_values(
        self,
        X: np.ndarray,
        *,
        name: str,
    ) -> None:
        for index, dimension in zip(self.cat_idxs, self.cat_dims):
            values = X[:, index]

            if not np.equal(values, np.floor(values)).all():
                raise ValueError(
                    f"{name} categorical feature {index} must contain integers"
                )

            if (values < 0).any() or (values >= dimension).any():
                raise ValueError(
                    f"{name} categorical feature {index} must contain "
                    f"values in [0, {dimension - 1}]"
                )

    def _validate_X(
        self,
        X: np.ndarray,
        *,
        name: str,
    ) -> np.ndarray:
        if not isinstance(X, np.ndarray):
            raise TypeError(f"{name} must be a NumPy array")

        if X.ndim != 2:
            raise ValueError(f"{name} must be a 2D array")

        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError(f"{name} cannot be empty")

        if not np.issubdtype(X.dtype, np.number):
            raise TypeError(f"{name} must contain numeric values")

        if not np.isfinite(X).all():
            raise ValueError(f"{name} must contain only finite values")

        if self.n_features is not None:
            if X.shape[1] != self.n_features:
                raise ValueError(
                    f"{name} must have {self.n_features} features"
                )

        if max(self.cat_idxs, default=-1) >= X.shape[1]:
            raise ValueError(
                "A categorical index exceeds the number of features"
            )
        
        self._validate_categorical_values(X, name=name)

        return X.astype(np.float32, copy=False)

    def _build_estimator(self):
        estimator_class = (
            TabNetClassifier
            if self.task == "classification"
            else TabNetRegressor
        )

        optimizer_name = self.training.get("optimizer", "Adam")

        optimizer_classes = {
            "Adam": torch.optim.Adam,
            "AdamW": torch.optim.AdamW,
        }

        if optimizer_name not in optimizer_classes:
            raise ValueError(
                f"Unsupported optimizer: {optimizer_name}"
            )

        optimizer_params = self.training.get(
            "optimizer_params",
            {},
        ).copy()

        if "learning_rate" in self.training:
            optimizer_params["lr"] = self.training["learning_rate"]

        if "weight_decay" in self.training:
            optimizer_params["weight_decay"] = self.training[
                "weight_decay"
            ]

        return estimator_class(
            cat_idxs=self.cat_idxs,
            cat_dims=self.cat_dims,
            seed=self.seed,
            device_name=self.device_name,
            verbose=0,
            optimizer_fn=optimizer_classes[optimizer_name],
            optimizer_params=optimizer_params,
            **self.architecture,
        )

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        *,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> "TabNetModel":
        if (X_val is None) != (y_val is None):
            raise ValueError(
                "X_val and y_val must both be provided or both be None"
            )

        X_train = self._validate_X(X_train, name="X_train")
        y_train = np.asarray(y_train)

        if y_train.ndim != 1:
            raise ValueError("y_train must be a 1D array")

        if len(X_train) != len(y_train):
            raise ValueError("X_train and y_train must have equal lengths")

        if self.task == "classification":
            if len(np.unique(y_train)) < 2:
                raise ValueError(
                    "Classification requires at least two training classes"
                )
        else:
            if not np.issubdtype(y_train.dtype, np.number):
                raise TypeError("Regression targets must be numeric")
            if not np.isfinite(y_train).all():
                raise ValueError("Regression targets must be finite")

            y_train = y_train.reshape(-1, 1)

        eval_set = None

        if X_val is not None and y_val is not None:
            X_val = self._validate_X(X_val, name="X_val")
            y_val = np.asarray(y_val)

            if y_val.ndim != 1:
                raise ValueError("y_val must be a 1D array")

            if len(X_val) != len(y_val):
                raise ValueError("X_val and y_val must have equal lengths")

            if self.task == "regression":
                if not np.issubdtype(y_val.dtype, np.number):
                    raise TypeError("Regression targets must be numeric")
                if not np.isfinite(y_val).all():
                    raise ValueError("Regression targets must be finite")

                y_val = y_val.reshape(-1, 1)

            eval_set = [(X_val, y_val)]

        fit_params = {
            key: value
            for key, value in self.training.items()
            if key not in {
                "optimizer",
                "optimizer_params",
                "learning_rate",
                "weight_decay",
                "seed",
            }
        }

        fit_params.setdefault(
            "eval_metric",
            ["logloss"] if self.task == "classification" else ["mse"],
        )

        fit_params.setdefault("drop_last", False)

        self.n_features = X_train.shape[1]
        self.estimator = self._build_estimator()

        self.estimator.fit(
            X_train=X_train,
            y_train=y_train,
            eval_set=eval_set,
            compute_importance=False,
            **fit_params,
        )

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.estimator is None:
            raise RuntimeError("The model must be fitted before prediction")

        X = self._validate_X(X, name="X")

        predictions = self.estimator.predict(X)

        predictions = np.asarray(predictions)

        if self.task == "regression":
            predictions = predictions.reshape(-1)

        return predictions

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.task != "classification":
            raise RuntimeError(
                "predict_proba is only available for classification"
            )

        if self.estimator is None:
            raise RuntimeError("The model must be fitted before prediction")

        X = self._validate_X(X, name="X")
        return self.estimator.predict_proba(X)
