from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import QuantileTransformer


@dataclass
class PreprocessedFeatures:
    X_cont: np.ndarray
    X_cat: np.ndarray

    feature_names: tuple[str, ...]
    numerical_features: tuple[str, ...]
    categorical_features: tuple[str, ...]

    cat_cardinalities: list[int]


@dataclass
class TabNetFeatures:
    X: np.ndarray
    cat_idxs: list[int]
    cat_dims: list[int]

    feature_names: tuple[str, ...]


@dataclass
class TabularPreprocessor:
    numerical_features: tuple[str, ...] = ()
    categorical_features: tuple[str, ...] = ()

    numerical_medians: dict[str, float] = field(default_factory=dict)
    numerical_transformer: QuantileTransformer | None = None

    category_mappings: dict[str, dict[Any, int]] = field(default_factory=dict)

    feature_names: tuple[str, ...] = ()
    fitted: bool = False

    def fit(
        self,
        X: pd.DataFrame,
        *,
        numerical_features: tuple[str, ...],
        categorical_features: tuple[str, ...],
    ) -> "TabularPreprocessor":
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame.")

        if X.empty:
            raise ValueError("Cannot fit preprocessing on an empty DataFrame.")

        if X.columns.has_duplicates:
            raise ValueError("Duplicate feature names are not supported.")

        self.fitted = False

        numerical_features = tuple(numerical_features)
        categorical_features = tuple(categorical_features)

        if set(numerical_features) & set(categorical_features):
            raise ValueError(
                "A feature cannot be both numerical and categorical."
            )

        declared_features = set(numerical_features) | set(categorical_features)

        if declared_features != set(X.columns):
            raise ValueError(
                "Declared feature types do not match the DataFrame columns. "
                f"Missing: {set(X.columns) - declared_features}. "
                f"Unexpected: {declared_features - set(X.columns)}."
            )

        # Preserve the DataFrame's original feature order.
        ordered_numerical = tuple(
            column for column in X.columns
            if column in numerical_features
        )

        ordered_categorical = tuple(
            column for column in X.columns
            if column in categorical_features
        )

        # Fit numerical imputation values using training data only.
        numerical_medians = {}
        numerical_columns = []

        for column in ordered_numerical:
            values = pd.to_numeric(X[column], errors="coerce")
            values = values.replace([np.inf, -np.inf], np.nan)

            median = values.median()

            if pd.isna(median):
                raise ValueError(
                    f"Numerical feature '{column}' contains no valid values."
                )

            filled = values.fillna(median).to_numpy(dtype=np.float64)

            numerical_medians[column] = float(median)
            numerical_columns.append(filled)

        # Fit a Gaussian quantile transformation on imputed training data.
        numerical_transformer = None

        if numerical_columns:
            X_numerical = np.column_stack(numerical_columns)

            numerical_transformer = QuantileTransformer(
                n_quantiles=min(1000, len(X)),
                output_distribution="normal",
                subsample=10000,
                random_state=42,
            )

            numerical_transformer.fit(X_numerical)

        # Fit categorical vocabularies using training data only.
        category_mappings = {}

        for column in ordered_categorical:
            values = X[column].dropna().unique().tolist()

            # Index 0 is reserved for missing/unseen values.
            category_mappings[column] = {
                value: index
                for index, value in enumerate(values, start=1)
            }

        # Update fitted state only after all fitting operations succeed.
        self.numerical_features = ordered_numerical
        self.categorical_features = ordered_categorical
        self.numerical_medians = numerical_medians
        self.numerical_transformer = numerical_transformer
        self.category_mappings = category_mappings
        self.feature_names = tuple(X.columns)

        self.fitted = True
        return self

    def _validate_input(self, X: pd.DataFrame) -> None:
        if not self.fitted:
            raise RuntimeError("Preprocessor has not been fitted.")

        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame.")

        if X.columns.has_duplicates:
            raise ValueError("Duplicate feature names are not supported.")

        if set(X.columns) != set(self.feature_names):
            raise ValueError(
                "Input columns do not match the fitted feature columns."
            )

    def _transform_numerical(self, X: pd.DataFrame) -> np.ndarray:
        if not self.numerical_features:
            return np.empty((len(X), 0), dtype=np.float32)

        if self.numerical_transformer is None:
            raise RuntimeError(
                "Numerical transformer is missing despite numerical features."
            )

        columns = []

        for column in self.numerical_features:
            values = pd.to_numeric(X[column], errors="coerce")
            values = values.replace([np.inf, -np.inf], np.nan)
            values = values.fillna(self.numerical_medians[column])

            columns.append(values.to_numpy(dtype=np.float64))

        X_numerical = np.column_stack(columns)

        transformed = self.numerical_transformer.transform(X_numerical)

        if not np.isfinite(transformed).all():
            raise ValueError(
                "Non-finite values encountered after quantile transformation."
            )

        result = transformed.astype(np.float32)

        if not np.isfinite(result).all():
            raise ValueError(
                "Non-finite values encountered after float32 conversion."
            )

        return result

    def _transform_categorical(self, X: pd.DataFrame) -> np.ndarray:
        if not self.categorical_features:
            return np.empty((len(X), 0), dtype=np.int64)

        columns = []

        for column in self.categorical_features:
            mapping = self.category_mappings[column]

            encoded = (
                X[column]
                .map(mapping)
                .fillna(0)
                .to_numpy(dtype=np.int64)
            )

            columns.append(encoded)

        return np.column_stack(columns)

    def transform_ft_transformer(
        self,
        X: pd.DataFrame,
    ) -> PreprocessedFeatures:
        self._validate_input(X)

        X = X.loc[:, self.feature_names]

        X_cont = self._transform_numerical(X)
        X_cat = self._transform_categorical(X)

        cardinalities = [
            len(self.category_mappings[column]) + 1
            for column in self.categorical_features
        ]

        return PreprocessedFeatures(
            X_cont=X_cont,
            X_cat=X_cat,
            feature_names=self.feature_names,
            numerical_features=self.numerical_features,
            categorical_features=self.categorical_features,
            cat_cardinalities=cardinalities,
        )

    def transform_tabnet(self, X: pd.DataFrame) -> TabNetFeatures:
        self._validate_input(X)

        X = X.loc[:, self.feature_names]

        numerical = self._transform_numerical(X)
        categorical = self._transform_categorical(X).astype(np.float32)

        # Reconstruct the original feature order.
        numerical_positions = {
            name: index
            for index, name in enumerate(self.numerical_features)
        }

        categorical_positions = {
            name: index
            for index, name in enumerate(self.categorical_features)
        }

        columns = []
        cat_idxs = []
        cat_dims = []

        for position, name in enumerate(self.feature_names):
            if name in numerical_positions:
                columns.append(
                    numerical[:, numerical_positions[name]]
                )
            else:
                categorical_index = categorical_positions[name]

                columns.append(
                    categorical[:, categorical_index]
                )

                cat_idxs.append(position)
                cat_dims.append(
                    len(self.category_mappings[name]) + 1
                )

        X_combined = np.column_stack(columns).astype(np.float32)

        return TabNetFeatures(
            X=X_combined,
            cat_idxs=cat_idxs,
            cat_dims=cat_dims,
            feature_names=self.feature_names,
        )
