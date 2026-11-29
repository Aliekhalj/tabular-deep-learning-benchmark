import numpy as np
import pandas as pd
import pytest

from tabular_benchmark.data.splitting import split_dataset


@pytest.fixture
def classification_data():
    rng = np.random.default_rng(42)

    X = pd.DataFrame({
        "feature_1": rng.normal(size=10000),
        "feature_2": rng.normal(size=10000),
    })

    y = pd.Series(
        rng.choice(["class_a", "class_b"], size=10000),
        name="target",
        dtype="category",
    )

    return X, y


def test_partition_sizes(classification_data):
    X, y = classification_data
    split = split_dataset(X, y, task="classification")

    assert len(split.X_train) == 6099
    assert len(split.X_val) == 901
    assert len(split.X_test) == 3000


def test_all_rows_preserved(classification_data):
    X, y = classification_data
    split = split_dataset(X, y, task="classification")

    total = (
        len(split.X_train)
        + len(split.X_val)
        + len(split.X_test)
    )

    assert total == len(X)


def test_partitions_are_disjoint(classification_data):
    X, y = classification_data
    split = split_dataset(X, y, task="classification")

    train = set(split.X_train.index)
    val = set(split.X_val.index)
    test = set(split.X_test.index)

    assert train.isdisjoint(val)
    assert train.isdisjoint(test)
    assert val.isdisjoint(test)


def test_classification_stratification(classification_data):
    X, y = classification_data
    split = split_dataset(X, y, task="classification")

    original_ratio = y.value_counts(normalize=True)
    train_ratio = split.y_train.value_counts(normalize=True)

    for label in original_ratio.index:
        assert abs(original_ratio[label] - train_ratio[label]) < 0.02


def test_reproducibility(classification_data):
    X, y = classification_data

    first = split_dataset(X, y, task="classification")
    second = split_dataset(X, y, task="classification")

    assert first.X_train.equals(second.X_train)
    assert first.X_val.equals(second.X_val)
    assert first.X_test.equals(second.X_test)


def test_invalid_task(classification_data):
    X, y = classification_data

    with pytest.raises(ValueError):
        split_dataset(X, y, task="invalid")
