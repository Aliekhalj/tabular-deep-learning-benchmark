import pytest

from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from xgboost import XGBClassifier, XGBRegressor

from tabular_benchmark.models.baselines import build_baseline_models


@pytest.mark.parametrize(
    ("task", "expected_types"),
    [
        (
            "classification",
            {
                "RandomForest": RandomForestClassifier,
                "GBT": GradientBoostingClassifier,
                "XGBoost": XGBClassifier,
            },
        ),
        (
            "regression",
            {
                "RandomForest": RandomForestRegressor,
                "GBT": GradientBoostingRegressor,
                "XGBoost": XGBRegressor,
            },
        ),
    ],
)
def test_builds_expected_models(task, expected_types):
    models = build_baseline_models(task)

    assert set(models) == set(expected_types)

    for name, expected_type in expected_types.items():
        assert isinstance(models[name], expected_type)


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_default_estimator_counts(task):
    models = build_baseline_models(task)

    for name in ("RandomForest", "GBT", "XGBoost"):
        assert models[name].get_params()["n_estimators"] == 300


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_random_seed_is_applied(task):
    seed = 123
    models = build_baseline_models(task, seed=seed)

    for model in models.values():
        assert model.get_params()["random_state"] == seed


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_estimator_count_and_parallelism_are_configurable(task):
    models = build_baseline_models(
        task,
        n_estimators=150,
        n_jobs=2,
    )

    for name in ("RandomForest", "GBT", "XGBoost"):
        assert models[name].get_params()["n_estimators"] == 150

    for name in ("RandomForest", "XGBoost"):
        assert models[name].get_params()["n_jobs"] == 2


def test_classification_xgboost_configuration():
    model = build_baseline_models("classification")["XGBoost"]
    params = model.get_params()

    assert params["eval_metric"] == "logloss"
    assert params["verbosity"] == 0
    assert params["n_jobs"] == -1


def test_regression_xgboost_configuration():
    model = build_baseline_models("regression")["XGBoost"]
    params = model.get_params()

    assert params["verbosity"] == 0
    assert params["n_jobs"] == -1


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_factory_returns_independent_estimators(task):
    first = build_baseline_models(task)
    second = build_baseline_models(task)

    for name in first:
        assert first[name] is not second[name]


@pytest.mark.parametrize(
    "task",
    ["", "invalid", "Classification", "Regression", None],
)
def test_rejects_invalid_task(task):
    with pytest.raises(ValueError, match="task must be"):
        build_baseline_models(task)


@pytest.mark.parametrize("n_estimators", [0, -1])
def test_rejects_non_positive_estimator_count(n_estimators):
    with pytest.raises(ValueError, match="n_estimators must be positive"):
        build_baseline_models("classification", n_estimators=n_estimators)


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"seed": 1.5}, TypeError),
        ({"n_estimators": 10.5}, TypeError),
        ({"n_jobs": 1.5}, TypeError),
    ],
)
def test_rejects_invalid_argument_types(kwargs, error):
    with pytest.raises(error):
        build_baseline_models("classification", **kwargs)
