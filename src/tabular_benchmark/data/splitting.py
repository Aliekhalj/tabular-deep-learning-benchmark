from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split


@dataclass
class DatasetSplit:
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame

    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series


def split_dataset(
    X: pd.DataFrame,
    y: pd.Series,
    task: str,
    test_size: float = 0.30,
    validation_fraction: float = 0.1285714286,
    master_seed: int = 42,
    validation_seed: int = 501,
    classification_stratified: bool = True,
) -> DatasetSplit:
    """
    Split a dataset into training, validation, and test partitions.

    validation_fraction is relative to the remaining training
    partition after the test split.

    With the benchmark defaults, the approximate proportions are:
        Training:   61%
        Validation:  9%
        Test:       30%
    """

    if task not in {"classification", "regression"}:
        raise ValueError(f"Unsupported task: {task}")

    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1.")

    if not X.index.equals(y.index):
        raise ValueError("X and y must have identical indices.")

    if len(X) != len(y):
        raise ValueError("X and y must have the same number of rows.")

    stratify = (
        y if task == "classification" and classification_stratified
        else None
    )

    # First split: 70% development data, 30% held-out test data.
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=master_seed,
        stratify=stratify,
    )

    # Second split: separate validation data from the development data.
    validation_stratify = (
        y_train_val
        if task == "classification" and classification_stratified
        else None
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=validation_fraction,
        random_state=validation_seed,
        stratify=validation_stratify,
    )

    return DatasetSplit(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
    )
