from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, r2_score


def get_metric_name(task: str) -> str:
    """Return the benchmark metric name for a task."""
    if task == "classification":
        return "accuracy"

    if task == "regression":
        return "r2"

    raise ValueError(
        "task must be either 'classification' or 'regression'"
    )


def score_predictions(
    y_true: Any,
    y_pred: Any,
    task: str,
) -> float:
    """Calculate the benchmark selection/evaluation metric.

    Classification: accuracy (higher is better).
    Regression: R² (higher is better).
    """
    get_metric_name(task)  # Validate task.

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_true.ndim != 1 or y_pred.ndim != 1:
        raise ValueError("y_true and y_pred must be one-dimensional")

    if len(y_true) == 0 or len(y_pred) == 0:
        raise ValueError("y_true and y_pred cannot be empty")

    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have equal lengths")

    if task == "classification":
        return float(accuracy_score(y_true, y_pred))

    try:
        y_true = y_true.astype(np.float64)
        y_pred = y_pred.astype(np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "Regression targets and predictions must be numeric"
        ) from error

    if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
        raise ValueError(
            "Regression targets and predictions must be finite"
        )

    if len(y_true) < 2:
        raise ValueError(
            "R² requires at least two observations"
        )

    return float(r2_score(y_true, y_pred))
