import pytest

from tabular_benchmark.tuning.search_spaces import (
    LogUniformInt,
    get_baseline_search_space,
    sample_baseline_configs,
)


MODELS = ["RandomForest", "GBT", "XGBoost"]
TASKS = ["classification", "regression"]


@pytest.mark.parametrize("model_name", MODELS)
@pytest.mark.parametrize("task", TASKS)
def test_search_space_exists(model_name, task):
    space = get_baseline_search_space(model_name, task)

    assert isinstance(space, dict)
    assert space


@pytest.mark.parametrize("model_name", MODELS)
@pytest.mark.parametrize("task", TASKS)
def test_sampler_returns_requested_number_of_configs(model_name, task):
    configs = sample_baseline_configs(
        model_name,
        task,
        n_trials=10,
        seed=42,
    )

    assert len(configs) == 10


@pytest.mark.parametrize("model_name", MODELS)
@pytest.mark.parametrize("task", TASKS)
def test_all_configs_are_sampled(model_name, task):
    configs = sample_baseline_configs(
        model_name,
        task,
        n_trials=5,
    )

    assert len(configs) == 5
    assert all(config for config in configs)


@pytest.mark.parametrize("model_name", MODELS)
@pytest.mark.parametrize("task", TASKS)
def test_configs_are_reproducible(model_name, task):
    first = sample_baseline_configs(
        model_name,
        task,
        n_trials=10,
        seed=123,
    )
    second = sample_baseline_configs(
        model_name,
        task,
        n_trials=10,
        seed=123,
    )

    assert first == second


@pytest.mark.parametrize("model_name", MODELS)
@pytest.mark.parametrize("task", TASKS)
def test_configs_are_unique(model_name, task):
    configs = sample_baseline_configs(
        model_name,
        task,
        n_trials=50,
        seed=42,
    )

    serialized = [
        str(sorted(config.items()))
        for config in configs
    ]

    assert len(serialized) == len(set(serialized))


@pytest.mark.parametrize("model_name", MODELS)
def test_classification_and_regression_spaces_differ_where_required(
    model_name,
):
    classification = get_baseline_search_space(
        model_name,
        "classification",
    )
    regression = get_baseline_search_space(
        model_name,
        "regression",
    )

    if model_name == "RandomForest":
        assert classification["criterion"] == ["gini", "entropy"]
        assert regression["criterion"] == [
            "squared_error",
            "absolute_error",
        ]

    elif model_name == "GBT":
        assert classification["loss"] == [
            "log_loss",
            "exponential",
        ]
        assert regression["loss"] == [
            "squared_error",
            "absolute_error",
            "huber",
        ]


@pytest.mark.parametrize("model_name", MODELS)
def test_sampled_configurations_have_expected_parameters(model_name):
    configs = sample_baseline_configs(
        model_name,
        "classification",
        n_trials=20,
        seed=42,
    )

    for config in configs[1:]:
        assert config

        if model_name == "RandomForest":
            assert set(config) == {
                "max_depth",
                "n_estimators",
                "max_features",
                "min_samples_split",
                "min_samples_leaf",
                "bootstrap",
                "min_impurity_decrease",
                "criterion",
            }

        elif model_name == "GBT":
            assert set(config) == {
                "learning_rate",
                "subsample",
                "n_estimators",
                "criterion",
                "max_depth",
                "min_samples_split",
                "min_samples_leaf",
                "min_impurity_decrease",
                "max_leaf_nodes",
                "loss",
            }

        elif model_name == "XGBoost":
            assert set(config) == {
                "max_depth",
                "n_estimators",
                "min_child_weight",
                "subsample",
                "learning_rate",
                "colsample_bylevel",
                "colsample_bytree",
                "gamma",
                "reg_lambda",
                "reg_alpha",
            }





def test_log_uniform_integer_sampler():
    sampler = LogUniformInt(1, 100)

    value = sampler.rvs(random_state=42)

    assert isinstance(value, int)
    assert 1 <= value <= 100


@pytest.mark.parametrize(
    ("low", "high"),
    [(0, 10), (-1, 10), (10, 10), (20, 10)],
)
def test_log_uniform_integer_rejects_invalid_bounds(low, high):
    with pytest.raises(ValueError):
        LogUniformInt(low, high)


@pytest.mark.parametrize(
    ("model_name", "task"),
    [
        ("invalid", "classification"),
        ("RandomForest", "invalid"),
    ],
)
def test_rejects_invalid_search_space_arguments(model_name, task):
    with pytest.raises(ValueError):
        get_baseline_search_space(model_name, task)


def test_rejects_invalid_trial_count():
    with pytest.raises(ValueError, match="n_trials"):
        sample_baseline_configs(
            "RandomForest",
            "classification",
            n_trials=0,
        )

@pytest.mark.parametrize("model_name", MODELS)
@pytest.mark.parametrize("task", TASKS)
def test_returns_requested_number_of_trials(model_name, task):
    configs = sample_baseline_configs(
        model_name,
        task,
        n_trials=50,
        seed=502,
    )

    assert len(configs) == 50
    assert all(config for config in configs)