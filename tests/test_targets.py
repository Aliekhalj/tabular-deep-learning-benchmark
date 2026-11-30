import numpy as np
import pytest

from tabular_benchmark.training.targets import TargetPreprocessor


def test_classification_encoding():
    y = np.array(["cat", "dog", "cat", "bird", "dog"])

    processor = TargetPreprocessor("classification")
    processor.fit(y)

    transformed = processor.transform(y)

    assert transformed.dtype == np.int64
    assert set(transformed) == {0, 1, 2}
    assert processor.n_classes == 3


def test_classification_inverse_transform():
    y = np.array(["cat", "dog", "bird"])

    processor = TargetPreprocessor("classification").fit(y)

    transformed = processor.transform(y)
    restored = processor.inverse_transform(transformed)

    np.testing.assert_array_equal(restored, y)


def test_validation_uses_training_encoding():
    y_train = np.array(["low", "medium", "high"])
    y_val = np.array(["high", "low"])

    processor = TargetPreprocessor("classification").fit(y_train)

    transformed = processor.transform(y_val)

    np.testing.assert_array_equal(
        processor.inverse_transform(transformed),
        y_val,
    )


def test_unseen_class_rejected():
    processor = TargetPreprocessor("classification")
    processor.fit(np.array(["cat", "dog"]))

    with pytest.raises(ValueError, match="not seen"):
        processor.transform(np.array(["bird"]))


def test_regression_targets():
    y = np.array([1.5, 2.5, 3.5])

    processor = TargetPreprocessor("regression").fit(y)
    transformed = processor.transform(y)

    assert transformed.dtype == np.float32
    np.testing.assert_allclose(transformed, y)


def test_regression_inverse_transform():
    y = np.array([1.5, 2.5, 3.5])

    processor = TargetPreprocessor("regression").fit(y)

    np.testing.assert_array_equal(
        processor.inverse_transform(processor.transform(y)),
        processor.transform(y),
    )


def test_invalid_task():
    with pytest.raises(ValueError, match="task"):
        TargetPreprocessor("invalid")


def test_unfitted_transform():
    processor = TargetPreprocessor("classification")

    with pytest.raises(RuntimeError, match="fitted"):
        processor.transform(np.array([1, 2]))


def test_single_class_rejected():
    processor = TargetPreprocessor("classification")

    with pytest.raises(ValueError, match="two classes"):
        processor.fit(np.array(["cat", "cat", "cat"]))


def test_empty_targets_rejected():
    processor = TargetPreprocessor("regression")

    with pytest.raises(ValueError, match="empty"):
        processor.fit(np.array([]))


def test_multidimensional_targets_rejected():
    processor = TargetPreprocessor("regression")

    with pytest.raises(ValueError, match="1D"):
        processor.fit(np.array([[1.0], [2.0]]))


def test_non_numeric_regression_targets_rejected():
    processor = TargetPreprocessor("regression")

    with pytest.raises(TypeError, match="numeric"):
        processor.fit(np.array(["one", "two"]))


def test_non_finite_regression_targets_rejected():
    processor = TargetPreprocessor("regression")

    with pytest.raises(ValueError, match="finite"):
        processor.fit(np.array([1.0, np.nan, 3.0]))


def test_missing_classification_targets_rejected():
    processor = TargetPreprocessor("classification")

    with pytest.raises(ValueError, match="missing"):
        processor.fit(np.array(["cat", None, "dog"], dtype=object))

def test_regression_inverse_transform_rejects_non_numeric():
    processor = TargetPreprocessor("regression").fit(
        np.array([1.0, 2.0, 3.0])
    )

    with pytest.raises(TypeError, match="numeric"):
        processor.inverse_transform(np.array(["one", "two"]))


def test_regression_inverse_transform_rejects_non_finite():
    processor = TargetPreprocessor("regression").fit(
        np.array([1.0, 2.0, 3.0])
    )

    with pytest.raises(ValueError, match="finite"):
        processor.inverse_transform(np.array([1.0, np.nan]))


def test_inverse_transform_rejects_empty_targets():
    processor = TargetPreprocessor("regression").fit(
        np.array([1.0, 2.0, 3.0])
    )

    with pytest.raises(ValueError, match="empty"):
        processor.inverse_transform(np.array([]))