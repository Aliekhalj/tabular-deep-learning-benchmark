from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml

import gzip
import json
from urllib.request import urlopen


@dataclass
class LoadedDataset:
    """Raw dataset and metadata retrieved from OpenML."""

    X: pd.DataFrame
    y: pd.Series

    name: str
    openml_id: int
    target_name: str

    feature_names: tuple[str, ...]
    feature_dtypes: dict[str, Any]

    feature_types: dict[str, str]
    numerical_features: tuple[str, ...]
    categorical_features: tuple[str, ...]
    
    target_dtype: Any

    original_rows: int
    rows_after_missing: int
    final_rows: int
    removed_missing_rows: int
    sampled: bool

    


# Allow some variation in OpenML row counts while still catching
# accidental dataset mismatches.
MIN_ROW_COUNT_RATIO = 0.5
MAX_ROW_COUNT_RATIO = 1.5

def _load_openml_feature_metadata(
    openml_id: int,
    cache_dir: Path,
) -> dict[str, Any]:
    """Load OpenML feature metadata, using a local cache when available."""

    metadata_dir = (
        cache_dir
        / "openml"
        / "openml.org"
        / "api"
        / "v1"
        / "json"
        / "data"
        / "features"
    )

    cache_file = metadata_dir / f"{openml_id}.gz"

    if cache_file.exists():
        with gzip.open(cache_file, "rt", encoding="utf-8") as file:
            return json.load(file)

    url = f"https://www.openml.org/api/v1/json/data/features/{openml_id}"

    with urlopen(url, timeout=30) as response:
        metadata = json.loads(response.read())

    metadata_dir.mkdir(parents=True, exist_ok=True)

    with gzip.open(cache_file, "wt", encoding="utf-8") as file:
        json.dump(metadata, file)

    return metadata

def load_openml_dataset(
    name: str,
    dataset_config: Mapping[str, Any],
    data_config: Mapping[str, Any],
    master_seed: int = 42,
) -> LoadedDataset:
    """
    Download or load a dataset from the local OpenML cache.

    Processing order:
        1. Fetch the dataset.
        2. Validate its OpenML ID and dimensions.
        3. Drop rows containing missing values, if configured.
        4. Randomly sample at most max_samples rows, if necessary.

    Feature values, names, order, and pandas dtypes are preserved.
    No encoding or scaling is performed here.
    """

    # ---------------------------------------------------------
    # 1. Read and validate configuration
    # ---------------------------------------------------------

    openml_id = int(dataset_config["openml_id"])
    expected_rows = int(dataset_config["expected_rows"])
    expected_features = int(dataset_config["expected_features"])

    max_samples = int(data_config["max_samples"])
    cache_dir = Path(data_config["cache_dir"])
    drop_missing = bool(data_config["drop_rows_with_missing_values"])

    if max_samples <= 0:
        raise ValueError("max_samples must be greater than zero.")

    cache_dir.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------
    # 2. Fetch dataset from OpenML
    # ---------------------------------------------------------

    dataset = fetch_openml(
        data_id=openml_id,
        as_frame=True,
        parser="liac-arff",
        data_home=cache_dir,
        cache=True,
    )

    X = dataset.data.copy()
    y = dataset.target.copy()

    if not isinstance(X, pd.DataFrame):
        raise TypeError(
            f"Expected X to be a pandas DataFrame, got {type(X).__name__}."
        )

    # This benchmark expects one target column per dataset.
    if isinstance(y, pd.DataFrame):
        if y.shape[1] != 1:
            raise ValueError(
                f"Dataset '{name}' has {y.shape[1]} target columns; "
                "only single-target datasets are supported."
            )
        y = y.iloc[:, 0]

    if not isinstance(y, pd.Series):
        raise TypeError(
            f"Expected y to be a pandas Series, got {type(y).__name__}."
        )

    # ---------------------------------------------------------
    # 3. Validate OpenML ID and raw dimensions
    # ---------------------------------------------------------

    actual_id = dataset.details.get("id")

    if actual_id is None or int(actual_id) != openml_id:
        raise ValueError(
            f"OpenML ID mismatch for '{name}': "
            f"expected {openml_id}, got {actual_id}."
        )

    original_rows = len(X)
    actual_features = X.shape[1]

    if actual_features != expected_features:
        raise ValueError(
            f"Feature-count mismatch for '{name}': "
            f"expected {expected_features}, got {actual_features}."
        )

    minimum_rows = int(expected_rows * MIN_ROW_COUNT_RATIO)
    maximum_rows = int(expected_rows * MAX_ROW_COUNT_RATIO)

    if not minimum_rows <= original_rows <= maximum_rows:
        raise ValueError(
            f"Row-count mismatch for '{name}': "
            f"expected approximately {expected_rows} rows "
            f"(allowed range: {minimum_rows}-{maximum_rows}), "
            f"got {original_rows}."
        )

    if len(X) != len(y):
        raise ValueError(
            f"Feature/target row mismatch for '{name}': "
            f"X has {len(X)} rows, y has {len(y)} rows."
        )

    # ---------------------------------------------------------
    # 3.1. Validate source-declared feature metadata
    # ---------------------------------------------------------

    metadata = _load_openml_feature_metadata(openml_id, cache_dir)

    source_features = metadata["data_features"]["feature"]

    feature_types = {}
    numerical_features = []
    categorical_features = []

    for feature in source_features:
        is_target = feature.get("is_target") == "true"
        is_ignored = feature.get("is_ignore") == "true"
        is_row_identifier = feature.get("is_row_identifier") == "true"

        if is_target or is_ignored or is_row_identifier:
            continue

        feature_name = feature["name"]
        data_type = feature["data_type"]

        if data_type not in {"numeric", "nominal"}:
            raise ValueError(
                f"Unsupported feature type '{data_type}' "
                f"for feature '{feature_name}' in dataset '{name}'."
            )

        feature_types[feature_name] = data_type

        if data_type == "numeric":
            numerical_features.append(feature_name)
        else:
            categorical_features.append(feature_name)

    if set(feature_types) != set(X.columns):
        raise ValueError(
            f"OpenML feature metadata does not match loaded columns "
            f"for '{name}'. "
            f"Missing from metadata: {set(X.columns) - set(feature_types)}. "
            f"Unexpected in metadata: {set(feature_types) - set(X.columns)}."
        )

    # Preserve the original DataFrame column order.
    numerical_features = tuple(
        column for column in X.columns if column in numerical_features
    )
    categorical_features = tuple(
        column for column in X.columns if column in categorical_features
    )

    # ---------------------------------------------------------
    # 4. Handle missing rows
    # ---------------------------------------------------------

    missing_mask = X.isna().any(axis=1) | y.isna()
    removed_missing_rows = int(missing_mask.sum())

    if drop_missing:
        X = X.loc[~missing_mask].copy()
        y = y.loc[~missing_mask].copy()

    rows_after_missing = len(X)

    if rows_after_missing == 0:
        raise ValueError(
            f"Dataset '{name}' contains no rows after missing-value handling."
        )

    # ---------------------------------------------------------
    # 5. Reproducible sampling
    # ---------------------------------------------------------

    sampled = len(X) > max_samples

    if sampled:
        rng = np.random.default_rng(master_seed)

        # Sort positions afterwards to retain the original row order.
        positions = rng.choice(
            len(X),
            size=max_samples,
            replace=False,
        )
        positions.sort()

        X = X.iloc[positions].copy()
        y = y.iloc[positions].copy()

    # ---------------------------------------------------------
    # 6. Preserve original feature metadata
    # ---------------------------------------------------------

    feature_names = tuple(X.columns)
    feature_dtypes = X.dtypes.to_dict()

    target_name = str(y.name) if y.name is not None else "target"
    target_dtype = y.dtype

    return LoadedDataset(
        X=X,
        y=y,
        name=name,
        openml_id=openml_id,
        target_name=target_name,
        feature_names=feature_names,
        feature_dtypes=feature_dtypes,
        feature_types=feature_types,
        numerical_features=numerical_features,
        categorical_features=categorical_features,
        target_dtype=target_dtype,
        original_rows=original_rows,
        rows_after_missing=rows_after_missing,
        final_rows=len(X),
        removed_missing_rows=removed_missing_rows,
        sampled=sampled,
    )
