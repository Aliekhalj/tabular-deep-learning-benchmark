import numpy as np
import pytest

from tabular_benchmark.evaluation.metrics import (
    get_metric_name,
    score_predictions,
)


def test_classification_metric_name():
    assert get_metric_name("classification") == "accuracy"


def test_regression_metric_name():
    assert get_metric_name("regression") == "r2"


def test_invalid_task():
    with pytest.raises(ValueError):
        get_metric_name("invalid")


def test_classification_accuracy():
    y_true = np.array([0, 1, 1, 0, 1])
    y_pred = np.array([0, 1, 0, 0, 1])

    assert score_predictions(
        y_true, y_pred, "classification"
    ) == pytest.approx(0.8)


def test_perfect_classification_accuracy():
    y_true = np.array([0, 1, 2, 1])
    y_pred = np.array([0, 1, 2, 1])

    assert score_predictions(
        y_true, y_pred, "classification"
    ) == pytest.approx(1.0)


def test_regression_r2():
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.array([1.0, 2.0, 2.0, 4.0])

    assert score_predictions(
        y_true, y_pred, "regression"
    ) == pytest.approx(0.8)


def test_regression_r2_can_be_negative():
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([10.0, 10.0, 10.0])

    assert score_predictions(
        y_true, y_pred, "regression"
    ) < 0.0


@pytest.mark.parametrize(
    ("y_true", "y_pred"),
    [
        (np.array([]), np.array([])),
        (np.array([0, 1]), np.array([0])),
        (np.array([[0], [1]]), np.array([0, 1])),
        (np.array([0, 1]), np.array([[0], [1]])),
    ],
)
def test_invalid_prediction_shapes_and_lengths(y_true, y_pred):
    with pytest.raises(ValueError):
        score_predictions(y_true, y_pred, "classification")


def test_regression_rejects_non_numeric_values():
    with pytest.raises(ValueError, match="numeric"):
        score_predictions(
            ["a", "b"],
            ["a", "b"],
            "regression",
        )


def test_regression_rejects_non_finite_values():
    with pytest.raises(ValueError, match="finite"):
        score_predictions(
            np.array([1.0, np.nan]),
            np.array([1.0, 2.0]),
            "regression",
        )


def test_regression_requires_two_observations():
    with pytest.raises(ValueError, match="two observations"):
        score_predictions(
            np.array([1.0]),
            np.array([1.0]),
            "regression",
        )
