
import tomllib

from tabular_benchmark.data.loading import load_openml_dataset


def load_bank_marketing(seed=42):
    with open("configs/datasets.toml", "rb") as f:
        datasets = tomllib.load(f)["datasets"]

    with open("configs/benchmark.toml", "rb") as f:
        benchmark = tomllib.load(f)

    return load_openml_dataset(
        name="bank_marketing",
        dataset_config=datasets["bank_marketing"],
        data_config=benchmark["data"],
        master_seed=seed,
    )


def test_dataset_metadata():
    data = load_bank_marketing()

    assert data.name == "bank_marketing"
    assert data.openml_id == 44126
    assert data.X.shape == (10000, 7)
    assert data.target_name == "Class"


def test_feature_metadata():
    data = load_bank_marketing()

    assert tuple(data.X.columns) == data.feature_names
    assert data.X.dtypes.to_dict() == data.feature_dtypes


def test_feature_type_metadata():
    data = load_bank_marketing()

    assert set(data.feature_types) == set(data.feature_names)

    for feature_type in data.feature_types.values():
        assert feature_type in {"numeric", "nominal"}


def test_feature_type_order_matches_dataframe():
    data = load_bank_marketing()

    assert data.numerical_features + data.categorical_features
    assert set(data.numerical_features).isdisjoint(
        data.categorical_features
    )
    assert set(data.numerical_features) | set(
        data.categorical_features
    ) == set(data.feature_names)

    expected_order = tuple(
        column
        for column in data.feature_names
        if column in data.numerical_features
        or column in data.categorical_features
    )

    assert expected_order == data.feature_names


def test_bank_marketing_features_are_numerical():
    data = load_bank_marketing()

    assert data.numerical_features == data.feature_names
    assert data.categorical_features == ()


def test_sampling_is_reproducible():
    first = load_bank_marketing(seed=42)
    second = load_bank_marketing(seed=42)

    assert first.X.equals(second.X)
    assert first.y.equals(second.y)


def test_different_seeds_produce_different_samples():
    first = load_bank_marketing(seed=42)
    second = load_bank_marketing(seed=123)

    assert not first.X.equals(second.X)


def test_missing_value_accounting():
    data = load_bank_marketing()

    assert (
        data.original_rows - data.removed_missing_rows
        == data.rows_after_missing
    )


def test_sampling_accounting():
    data = load_bank_marketing()

    assert data.final_rows == min(data.rows_after_missing, 10000)
    assert data.sampled == (data.rows_after_missing > 10000)
