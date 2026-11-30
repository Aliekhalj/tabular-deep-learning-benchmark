import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder


class TargetPreprocessor:
    """Prepare classification and regression targets for model training."""

    def __init__(self, task: str) -> None:
        if task not in {"classification", "regression"}:
            raise ValueError(
                "task must be either 'classification' or 'regression'"
            )

        self.task = task
        self.encoder: LabelEncoder | None = None
        self.fitted = False

    def fit(self, y: np.ndarray) -> "TargetPreprocessor":
        # Clear previous state before attempting a new fit.
        self.fitted = False
        self.encoder = None

        y = np.asarray(y)

        if y.ndim != 1:
            raise ValueError("Targets must be a 1D array")

        if len(y) == 0:
            raise ValueError("Targets cannot be empty")

        if self.task == "classification":
            if pd.isna(y).any():
                raise ValueError(
                    "Classification targets cannot contain missing values"
                )

            encoder = LabelEncoder()
            encoder.fit(y)

            if len(encoder.classes_) < 2:
                raise ValueError(
                    "Classification requires at least two classes"
                )

            self.encoder = encoder

        else:
            if not np.issubdtype(y.dtype, np.number):
                raise TypeError("Regression targets must be numeric")

            if not np.isfinite(y).all():
                raise ValueError("Regression targets must be finite")

        self.fitted = True
        return self

    def transform(self, y: np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("TargetPreprocessor must be fitted first")

        y = np.asarray(y)

        if y.ndim != 1:
            raise ValueError("Targets must be a 1D array")

        if len(y) == 0:
            raise ValueError("Targets cannot be empty")

        if self.task == "classification":
            if pd.isna(y).any():
                raise ValueError(
                    "Classification targets cannot contain missing values"
                )

            try:
                return self.encoder.transform(y).astype(np.int64)
            except ValueError as error:
                raise ValueError(
                    "Targets contain classes not seen during fitting"
                ) from error

        if not np.issubdtype(y.dtype, np.number):
            raise TypeError("Regression targets must be numeric")

        if not np.isfinite(y).all():
            raise ValueError("Regression targets must be finite")

        return y.astype(np.float32)

    def inverse_transform(self, y: np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("TargetPreprocessor must be fitted first")

        y = np.asarray(y)

        if y.ndim != 1:
            raise ValueError("Targets must be a 1D array")

        if len(y) == 0:
            raise ValueError("Targets cannot be empty")

        if self.task == "regression":
            if not np.issubdtype(y.dtype, np.number):
                raise TypeError("Regression targets must be numeric")

            if not np.isfinite(y).all():
                raise ValueError("Regression targets must be finite")

            return y

        if not np.issubdtype(y.dtype, np.number):
            raise TypeError("Encoded classification targets must be numeric")

        if not np.isfinite(y).all():
            raise ValueError("Encoded classification targets must be finite")

        if not np.equal(y, np.floor(y)).all():
            raise ValueError("Encoded classification targets must be integers")

        y = y.astype(np.int64)

        if ((y < 0) | (y >= self.n_classes)).any():
            raise ValueError("Encoded targets contain invalid class indices")

        return self.encoder.inverse_transform(y)

    @property
    def n_classes(self) -> int:
        if not self.fitted:
            raise RuntimeError("TargetPreprocessor must be fitted first")

        if self.task != "classification":
            raise RuntimeError(
                "n_classes is only available for classification"
            )

        return len(self.encoder.classes_)