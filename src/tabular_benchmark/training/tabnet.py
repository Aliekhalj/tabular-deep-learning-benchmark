from typing import Any

import numpy as np

from tabular_benchmark.training.results import TrainingResult


class TabNetTrainer:
    """Adapter for training TabNet through the existing TabNetModel wrapper."""

    def __init__(self, model: Any) -> None:
        if model.task not in {"classification", "regression"}:
            raise ValueError(
                "model.task must be either 'classification' or 'regression'"
            )

        self.model = model
        self.task = model.task

    def _get_history(self) -> dict[str, list[float]]:
        if self.model.estimator is None:
            raise RuntimeError("TabNet estimator was not initialized")

        history_object = getattr(
            self.model.estimator,
            "history",
            None,
        )

        if history_object is None or not hasattr(history_object, "history"):
            raise RuntimeError("TabNet did not expose training history")

        raw_history = history_object.history

        if "loss" not in raw_history:
            raise RuntimeError("TabNet history does not contain training loss")

        validation_key = (
            "val_0_logloss"
            if self.task == "classification"
            else "val_0_mse"
        )

        if validation_key not in raw_history:
            raise RuntimeError(
                f"TabNet history does not contain the expected validation "
                f"metric: {validation_key}"
            )

        train_loss = np.asarray(raw_history["loss"], dtype=np.float64)
        val_loss = np.asarray(
            raw_history[validation_key],
            dtype=np.float64,
        )

        if train_loss.ndim != 1 or val_loss.ndim != 1:
            raise RuntimeError("TabNet history metrics must be 1D")

        if len(train_loss) == 0 or len(val_loss) == 0:
            raise RuntimeError("TabNet history is empty")

        if len(train_loss) != len(val_loss):
            raise RuntimeError(
                "Training and validation histories have different lengths"
            )

        if not np.isfinite(train_loss).all():
            raise RuntimeError("TabNet training history contains non-finite values")

        if not np.isfinite(val_loss).all():
            raise RuntimeError(
                "TabNet validation history contains non-finite values"
            )

        return {
            "train_loss": train_loss.tolist(),
            "val_loss": val_loss.tolist(),
        }

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        *,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> TrainingResult:
        if X_val is None or y_val is None:
            raise ValueError(
                "Validation data is required for TabNet training"
            )

        X_train = np.asarray(X_train)
        X_val = np.asarray(X_val)
        y_train = np.asarray(y_train)
        y_val = np.asarray(y_val)

        if X_train.ndim != 2 or X_val.ndim != 2:
            raise ValueError("Feature arrays must be 2D")

        if X_train.shape[1] != X_val.shape[1]:
            raise ValueError(
                "Training and validation feature dimensions must match"
            )

        if y_train.ndim != 1 or y_val.ndim != 1:
            raise ValueError("Target arrays must be 1D")

        if len(X_train) != len(y_train):
            raise ValueError(
                "X_train and y_train must have equal lengths"
            )

        if len(X_val) != len(y_val):
            raise ValueError(
                "X_val and y_val must have equal lengths"
            )

        if len(y_train) == 0 or len(y_val) == 0:
            raise ValueError("Training and validation data cannot be empty")

        if self.task == "classification":
            if len(np.unique(y_train)) < 2:
                raise ValueError(
                    "Training requires at least two classes"
                )
            if not np.isin(np.unique(y_val), np.unique(y_train)).all():
                raise ValueError(
                    "Validation targets contain classes not seen in training"
                )

        self.model.fit(
            X_train,
            y_train,
            X_val=X_val,
            y_val=y_val,
        )

        history = self._get_history()

        val_losses = np.asarray(history["val_loss"])
        best_index = int(np.argmin(val_losses))

        return TrainingResult(
            model=self.model,
            best_epoch=best_index + 1,
            best_validation_loss=float(val_losses[best_index]),
            epochs_trained=len(history["train_loss"]),
            history=history,
        )
