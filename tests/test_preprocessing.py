import numpy as np
import pandas as pd
import pytest

from tabular_benchmark.data.preprocessing import TabularPreprocessor


def fit_preprocessor(
    X: pd.DataFrame,
    numerical: tuple[str, ...],
    categorical: tuple[str, ...],
) -> TabularPreprocessor:
    return TabularPreprocessor().fit(
        X,
        numerical_features=numerical,
        categorical_features=categorical,
    )


@pytest.fixture
def training_data():
    return pd.DataFrame({
        "age": [20.0, 30.0, 40.0, 50.0],
        "city": ["A", "B", "A", "C"],
        "income": [1000.0, 2000.0, 3000.0, 4000.0],
    })


@pytest.fixture
def fitted_preprocessor(training_data):
    return fit_preprocessor(
        training_data,
        numerical=("age", "income"),
        categorical=("city",),
    )


def test_feature_detection(fitted_preprocessor):
    assert fitted_preprocessor.numerical_features == ("age", "income")
    assert fitted_preprocessor.categorical_features == ("city",)


def test_numerical_quantile_transformation(
    fitted_preprocessor,
    training_data,
):
    result = fitted_preprocessor.transform_ft_transformer(training_data)

    assert result.X_cont.shape == (4, 2)
    assert np.isfinite(result.X_cont).all()

    # Quantile transformation should preserve feature ordering.
    assert np.all(np.diff(result.X_cont[:, 0]) >= 0)
    assert np.all(np.diff(result.X_cont[:, 1]) >= 0)

    # The fitted transformer should produce approximately
    # standard-normal values for this training dataset.
    assert np.allclose(
        result.X_cont.mean(axis=0),
        [0.0, 0.0],
        atol=1e-5,
    )


def test_categorical_encoding(fitted_preprocessor, training_data):
    result = fitted_preprocessor.transform_ft_transformer(training_data)

    assert result.X_cat.shape == (4, 1)
    assert result.X_cat.dtype == np.int64
    assert set(result.X_cat.ravel()) == {1, 2, 3}


def test_unknown_categories_map_to_zero(fitted_preprocessor):
    X = pd.DataFrame({
        "age": [25.0],
        "city": ["UNKNOWN_CITY"],
        "income": [1500.0],
    })

    result = fitted_preprocessor.transform_ft_transformer(X)

    assert result.X_cat[0, 0] == 0


def test_missing_values_are_handled(fitted_preprocessor):
    X = pd.DataFrame({
        "age": [np.nan],
        "city": [None],
        "income": [1500.0],
    })

    result = fitted_preprocessor.transform_ft_transformer(X)

    assert np.isfinite(result.X_cont).all()
    assert result.X_cat[0, 0] == 0


def test_ft_transformer_metadata(fitted_preprocessor, training_data):
    result = fitted_preprocessor.transform_ft_transformer(training_data)

    assert result.cat_cardinalities == [4]
    assert result.numerical_features == ("age", "income")
    assert result.categorical_features == ("city",)


def test_tabnet_representation(fitted_preprocessor, training_data):
    result = fitted_preprocessor.transform_tabnet(training_data)

    assert result.X.shape == (4, 3)
    assert result.cat_idxs == [1]
    assert result.cat_dims == [4]
    assert result.feature_names == ("age", "city", "income")


def test_column_order_independence(fitted_preprocessor, training_data):
    reordered = training_data[["income", "city", "age"]]

    result = fitted_preprocessor.transform_ft_transformer(reordered)

    assert result.feature_names == ("age", "city", "income")
    assert result.X_cont.shape == (4, 2)


def test_unfitted_preprocessor_raises_error():
    preprocessor = TabularPreprocessor()
    X = pd.DataFrame({"age": [20.0]})

    with pytest.raises(RuntimeError):
        preprocessor.transform_ft_transformer(X)


def test_ft_transformer_with_only_numerical_features():
    X = pd.DataFrame({
        "age": [20.0, 30.0, 40.0],
        "income": [1000.0, 2000.0, 3000.0],
    })

    preprocessor = fit_preprocessor(X, ("age", "income"), ())
    result = preprocessor.transform_ft_transformer(X)

    assert result.X_cont.shape == (3, 2)
    assert result.X_cat.shape == (3, 0)
    assert result.cat_cardinalities == []


def test_ft_transformer_with_only_categorical_features():
    X = pd.DataFrame({
        "city": ["A", "B", "C"],
        "occupation": ["Engineer", "Doctor", "Teacher"],
    })

    preprocessor = fit_preprocessor(X, (), ("city", "occupation"))
    result = preprocessor.transform_ft_transformer(X)

    assert result.X_cont.shape == (3, 0)
    assert result.X_cat.shape == (3, 2)
    assert len(result.cat_cardinalities) == 2


def test_tabnet_with_only_numerical_features():
    X = pd.DataFrame({
        "age": [20.0, 30.0, 40.0],
        "income": [1000.0, 2000.0, 3000.0],
    })

    preprocessor = fit_preprocessor(X, ("age", "income"), ())
    result = preprocessor.transform_tabnet(X)

    assert result.X.shape == (3, 2)
    assert result.cat_idxs == []
    assert result.cat_dims == []


def test_tabnet_with_only_categorical_features():
    X = pd.DataFrame({
        "city": ["A", "B", "C"],
        "occupation": ["Engineer", "Doctor", "Teacher"],
    })

    preprocessor = fit_preprocessor(X, (), ("city", "occupation"))
    result = preprocessor.transform_tabnet(X)

    assert result.X.shape == (3, 2)
    assert result.cat_idxs == [0, 1]
    assert len(result.cat_dims) == 2


def test_refitting_clears_previous_state(training_data):
    preprocessor = fit_preprocessor(
        training_data,
        ("age", "income"),
        ("city",),
    )

    new_data = pd.DataFrame({
        "temperature": [10.0, 20.0, 30.0],
        "country": ["Iran", "Japan", "Iran"],
    })

    preprocessor.fit(
        new_data,
        numerical_features=("temperature",),
        categorical_features=("country",),
    )

    assert preprocessor.feature_names == ("temperature", "country")
    assert preprocessor.numerical_features == ("temperature",)
    assert preprocessor.categorical_features == ("country",)

    assert set(preprocessor.numerical_medians) == {"temperature"}
    assert set(preprocessor.category_mappings) == {"country"}

    result = preprocessor.transform_ft_transformer(new_data)

    assert result.X_cont.shape == (3, 1)
    assert result.X_cat.shape == (3, 1)
    assert result.cat_cardinalities == [3]


def test_validation_data_does_not_change_fitted_statistics(training_data):
    preprocessor = fit_preprocessor(
        training_data,
        ("age", "income"),
        ("city",),
    )

    original_medians = preprocessor.numerical_medians.copy()

    original_quantiles = (
        preprocessor.numerical_transformer.quantiles_.copy()
    )

    validation_data = training_data.copy()

    validation_data["age"] = [1000, 2000, 3000, 4000]
    validation_data["income"] = [
        100000,
        200000,
        300000,
        400000,
    ]

    preprocessor.transform_ft_transformer(validation_data)

    assert preprocessor.numerical_medians == original_medians

    assert np.array_equal(
        preprocessor.numerical_transformer.quantiles_,
        original_quantiles,
    )


def test_infinite_numerical_values_are_imputed():
    X = pd.DataFrame({
        "feature": [1.0, 2.0, 3.0, 4.0],
    })

    preprocessor = fit_preprocessor(X, ("feature",), ())

    X_with_infinity = pd.DataFrame({
        "feature": [np.inf, -np.inf, 2.0],
    })

    result = preprocessor.transform_ft_transformer(X_with_infinity)

    assert np.isfinite(result.X_cont).all()
    assert result.X_cont[0, 0] == result.X_cont[1, 0]


def test_all_missing_numerical_feature_raises_error():
    X = pd.DataFrame({
        "feature": [np.nan, np.inf, -np.inf],
    })

    with pytest.raises(ValueError, match="contains no valid values"):
        fit_preprocessor(X, ("feature",), ())


def test_duplicate_columns_are_rejected_during_transform(
    fitted_preprocessor,
):
    X = pd.DataFrame(
        [[20.0, "A", 1000.0]],
        columns=["age", "city", "city"],
    )

    with pytest.raises(ValueError, match="Duplicate feature names"):
        fitted_preprocessor.transform_ft_transformer(X)


def test_failed_refit_leaves_preprocessor_unfitted(training_data):
    preprocessor = fit_preprocessor(
        training_data,
        ("age", "income"),
        ("city",),
    )

    invalid_data = pd.DataFrame({
        "valid_feature": [1.0, 2.0, 3.0],
        "invalid_feature": [np.nan, np.inf, -np.inf],
    })

    with pytest.raises(ValueError, match="contains no valid values"):
        preprocessor.fit(
            invalid_data,
            numerical_features=("valid_feature", "invalid_feature"),
            categorical_features=(),
        )

    assert preprocessor.fitted is False

    with pytest.raises(RuntimeError, match="has not been fitted"):
        preprocessor.transform_ft_transformer(training_data)


def test_overlapping_feature_declarations_raise_error():
    X = pd.DataFrame({"feature": [1.0, 2.0]})

    with pytest.raises(ValueError, match="both numerical and categorical"):
        fit_preprocessor(X, ("feature",), ("feature",))


def test_missing_feature_declaration_raises_error():
    X = pd.DataFrame({
        "age": [20.0, 30.0],
        "income": [1000.0, 2000.0],
    })

    with pytest.raises(ValueError, match="do not match"):
        fit_preprocessor(X, ("age",), ())


def test_unexpected_feature_declaration_raises_error():
    X = pd.DataFrame({"age": [20.0, 30.0]})

    with pytest.raises(ValueError, match="do not match"):
        fit_preprocessor(X, ("age", "income"), ())
