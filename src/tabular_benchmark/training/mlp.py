from copy import deepcopy
from typing import Any

import numpy as np
import torch
from torch import nn

from tabular_benchmark.training.results import TrainingResult


class MLPTrainer:
    """Train an MLP for mixed numerical and categorical tabular data."""

    def __init__(
        self,
        model: nn.Module,
        task: str,
        training_config: dict[str, Any] | None = None,
        device: str = "auto",
    ) -> None:
        if task not in {"classification", "regression"}:
            raise ValueError(
                "task must be either 'classification' or 'regression'"
            )

        self.model = model
        self.task = task
        self.config = training_config or {}

        self.max_epochs = int(self.config.get("max_epochs", 300))
        self.batch_size = int(self.config.get("batch_size", 256))
        self.early_stopping = bool(
            self.config.get("early_stopping", True)
        )
        self.patience = int(self.config.get("patience", 30))
        self.min_delta = float(self.config.get("min_delta", 0.0))
        self.seed = int(self.config.get("seed", 42))

        if self.max_epochs < 1:
            raise ValueError("max_epochs must be positive")

        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")

        if self.patience < 1:
            raise ValueError("patience must be positive")

        if self.min_delta < 0:
            raise ValueError("min_delta cannot be negative")

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = torch.device(device)

        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")

        self.model.to(self.device)

        learning_rate = float(
            self.config.get("learning_rate", 1e-3)
        )
        weight_decay = float(
            self.config.get("weight_decay", 1e-5)
        )

        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")

        if weight_decay < 0:
            raise ValueError("weight_decay cannot be negative")

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )

        if task == "classification":
            self.criterion = nn.CrossEntropyLoss()
        else:
            self.criterion = nn.MSELoss()

    @staticmethod
    def _prepare_features(
        X_num: torch.Tensor | np.ndarray | None,
        X_cat: torch.Tensor | np.ndarray | None,
        n_samples: int,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if X_num is None and X_cat is None:
            raise ValueError("At least one feature tensor is required")

        if X_num is not None:
            X_num = torch.as_tensor(X_num, dtype=torch.float32)

            if X_num.ndim != 2:
                raise ValueError("Numerical features must be 2D")

            if len(X_num) != n_samples:
                raise ValueError(
                    "Numerical features have an invalid length"
                )

            if X_num.shape[1] == 0:
                X_num = None
            elif not torch.isfinite(X_num).all():
                raise ValueError("Numerical features must be finite")

        if X_cat is not None:
            X_cat = torch.as_tensor(X_cat)

            if X_cat.ndim != 2:
                raise ValueError("Categorical features must be 2D")

            if len(X_cat) != n_samples:
                raise ValueError(
                    "Categorical features have an invalid length"
                )

            if X_cat.shape[1] == 0:
                X_cat = None
            else:
                if X_cat.is_floating_point():
                    if not torch.isfinite(X_cat).all():
                        raise ValueError(
                            "Categorical features must be finite"
                        )

                    if not torch.equal(X_cat, X_cat.round()):
                        raise ValueError(
                            "Categorical features must contain integers"
                        )

                X_cat = X_cat.to(dtype=torch.long)

                if (X_cat < 0).any():
                    raise ValueError(
                        "Categorical feature indices cannot be negative"
                    )

        if X_num is None and X_cat is None:
            raise ValueError("At least one feature column is required")

        return X_num, X_cat

    def _prepare_targets(
        self,
        y: np.ndarray | torch.Tensor,
        *,
        require_multiple_classes: bool = False,
    ) -> torch.Tensor:
        y = torch.as_tensor(y)

        if y.ndim != 1:
            raise ValueError("Targets must be 1D")

        if len(y) == 0:
            raise ValueError("Targets cannot be empty")

        if self.task == "classification":
            if y.is_floating_point():
                if not torch.isfinite(y).all():
                    raise ValueError(
                        "Classification targets must be finite"
                    )

                if not torch.equal(y, y.floor()):
                    raise ValueError(
                        "Classification targets must contain integer labels"
                    )

            y = y.to(dtype=torch.long)

            if (y < 0).any():
                raise ValueError(
                    "Classification labels cannot be negative"
                )

            if (
                require_multiple_classes
                and len(torch.unique(y)) < 2
            ):
                raise ValueError(
                    "Training requires at least two classes"
                )

            output_dim = getattr(self.model, "output_dim", None)

            if output_dim is not None and (y >= output_dim).any():
                raise ValueError(
                    "Classification target exceeds model output dimensions"
                )

        else:
            y = y.to(dtype=torch.float32)

            if not torch.isfinite(y).all():
                raise ValueError("Regression targets must be finite")

        return y

    def _forward(
        self,
        X_num: torch.Tensor | None,
        X_cat: torch.Tensor | None,
    ) -> torch.Tensor:
        if X_num is not None:
            X_num = X_num.to(self.device, non_blocking=True)

        if X_cat is not None:
            X_cat = X_cat.to(self.device, non_blocking=True)

        return self.model(X_num, X_cat)

    def _compute_loss(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        if self.task == "classification":
            return self.criterion(predictions, targets)

        return self.criterion(predictions.reshape(-1), targets)

    def _validate_feature_dimensions(
        self,
        X_train_num: torch.Tensor | None,
        X_train_cat: torch.Tensor | None,
        X_val_num: torch.Tensor | None,
        X_val_cat: torch.Tensor | None,
    ) -> None:
        if (X_train_num is None) != (X_val_num is None):
            raise ValueError(
                "Training and validation numerical features must match"
            )

        if (X_train_cat is None) != (X_val_cat is None):
            raise ValueError(
                "Training and validation categorical features must match"
            )

        if X_train_num is not None and X_val_num is not None:
            if X_train_num.shape[1] != X_val_num.shape[1]:
                raise ValueError(
                    "Training and validation numerical feature dimensions must match"
                )

        if X_train_cat is not None and X_val_cat is not None:
            if X_train_cat.shape[1] != X_val_cat.shape[1]:
                raise ValueError(
                    "Training and validation categorical feature dimensions must match"
                )

    def _evaluate(
        self,
        X_num: torch.Tensor | None,
        X_cat: torch.Tensor | None,
        y: torch.Tensor,
    ) -> float:
        self.model.eval()

        total_loss = 0.0
        n_samples = len(y)

        with torch.no_grad():
            for start in range(0, n_samples, self.batch_size):
                end = min(start + self.batch_size, n_samples)

                num_batch = (
                    X_num[start:end] if X_num is not None else None
                )
                cat_batch = (
                    X_cat[start:end] if X_cat is not None else None
                )
                target_batch = y[start:end].to(self.device)

                predictions = self._forward(num_batch, cat_batch)
                loss = self._compute_loss(predictions, target_batch)

                total_loss += loss.item() * (end - start)

        return total_loss / n_samples

    def _train_epoch(
        self,
        X_num: torch.Tensor | None,
        X_cat: torch.Tensor | None,
        y: torch.Tensor,
        generator: torch.Generator,
        epoch: int,
    ) -> float:
        self.model.train()

        permutation = torch.randperm(
            len(y),
            generator=generator,
        )

        total_loss = 0.0

        for start in range(0, len(y), self.batch_size):
            indices = permutation[start:start + self.batch_size]
            batch_indices = indices.tolist()

            num_batch = (
                X_num[batch_indices] if X_num is not None else None
            )
            cat_batch = (
                X_cat[batch_indices] if X_cat is not None else None
            )
            target_batch = y[indices].to(self.device)

            self.optimizer.zero_grad(set_to_none=True)

            predictions = self._forward(num_batch, cat_batch)
            loss = self._compute_loss(predictions, target_batch)

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite training loss at epoch {epoch}"
                )

            loss.backward()
            self.optimizer.step()

            total_loss += loss.item() * len(indices)

        return total_loss / len(y)

    def fit(
        self,
        *,
        X_train_num: torch.Tensor | np.ndarray | None,
        X_train_cat: torch.Tensor | np.ndarray | None,
        y_train: np.ndarray | torch.Tensor,
        X_val_num: torch.Tensor | np.ndarray | None,
        X_val_cat: torch.Tensor | np.ndarray | None,
        y_val: np.ndarray | torch.Tensor,
    ) -> TrainingResult:
        y_train = self._prepare_targets(
            y_train,
            require_multiple_classes=True,
        )
        y_val = self._prepare_targets(y_val)

        X_train_num, X_train_cat = self._prepare_features(
            X_train_num,
            X_train_cat,
            len(y_train),
        )
        X_val_num, X_val_cat = self._prepare_features(
            X_val_num,
            X_val_cat,
            len(y_val),
        )

        self._validate_feature_dimensions(
            X_train_num,
            X_train_cat,
            X_val_num,
            X_val_cat,
        )

        if self.task == "classification":
            train_classes = torch.unique(y_train)
            val_classes = torch.unique(y_val)

            if not torch.isin(val_classes, train_classes).all():
                raise ValueError(
                    "Validation targets contain classes not seen in training"
                )

        generator = torch.Generator()
        generator.manual_seed(self.seed)

        history = {
            "train_loss": [],
            "val_loss": [],
        }

        best_validation_loss = float("inf")
        best_epoch = 0
        epochs_without_improvement = 0
        best_state = None

        for epoch in range(1, self.max_epochs + 1):
            train_loss = self._train_epoch(
                X_train_num,
                X_train_cat,
                y_train,
                generator,
                epoch,
            )

            val_loss = self._evaluate(
                X_val_num,
                X_val_cat,
                y_val,
            )

            if not np.isfinite(val_loss):
                raise RuntimeError(
                    f"Non-finite validation loss at epoch {epoch}"
                )

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)

            if val_loss < best_validation_loss - self.min_delta:
                best_validation_loss = val_loss
                best_epoch = epoch
                best_state = deepcopy(self.model.state_dict())
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            if (
                self.early_stopping
                and epochs_without_improvement >= self.patience
            ):
                break

        if best_state is None:
            raise RuntimeError(
                "Training did not produce a valid checkpoint"
            )

        self.model.load_state_dict(best_state)

        return TrainingResult(
            model=self.model,
            best_epoch=best_epoch,
            best_validation_loss=best_validation_loss,
            epochs_trained=len(history["train_loss"]),
            history=history,
        )

    def fit_fixed_epochs(
        self,
        *,
        X_train_num: torch.Tensor | np.ndarray | None,
        X_train_cat: torch.Tensor | np.ndarray | None,
        y_train: np.ndarray | torch.Tensor,
    ) -> nn.Module:
        """Train for exactly max_epochs without validation or early stopping."""
        y_train = self._prepare_targets(
            y_train,
            require_multiple_classes=True,
        )

        X_train_num, X_train_cat = self._prepare_features(
            X_train_num,
            X_train_cat,
            len(y_train),
        )

        generator = torch.Generator()
        generator.manual_seed(self.seed)

        for epoch in range(1, self.max_epochs + 1):
            self._train_epoch(
                X_train_num,
                X_train_cat,
                y_train,
                generator,
                epoch,
            )

        return self.model
