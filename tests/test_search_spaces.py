import pytest

from tabular_benchmark.tuning.search_spaces import (
    sample_ft_transformer_configs,
    sample_tabnet_configs,
)


@pytest.mark.parametrize(
    "sampler",
    [
        sample_ft_transformer_configs,
        sample_tabnet_configs,
    ],
)
def test_returns_requested_number_of_trials(sampler):
    assert len(sampler(n_trials=50)) == 50


@pytest.mark.parametrize(
    "sampler",
    [
        sample_ft_transformer_configs,
        sample_tabnet_configs,
    ],
)
def test_baseline_is_first_trial(sampler):
    configs = sampler()

    assert configs[0] == sampler(n_trials=1)[0]


@pytest.mark.parametrize(
    "sampler",
    [
        sample_ft_transformer_configs,
        sample_tabnet_configs,
    ],
)
def test_sampling_is_reproducible(sampler):
    assert sampler(seed=123) == sampler(seed=123)


@pytest.mark.parametrize(
    "sampler",
    [
        sample_ft_transformer_configs,
        sample_tabnet_configs,
    ],
)
def test_different_seeds_produce_different_samples(sampler):
    first = sampler(seed=123)
    second = sampler(seed=456)

    assert first[0] == second[0]
    assert first[1:] != second[1:]


@pytest.mark.parametrize(
    "sampler",
    [
        sample_ft_transformer_configs,
        sample_tabnet_configs,
    ],
)
def test_configurations_are_unique(sampler):
    configs = sampler()

    serialized = [
        repr(config)
        for config in configs
    ]

    assert len(serialized) == len(set(serialized))


@pytest.mark.parametrize(
    "sampler",
    [
        sample_ft_transformer_configs,
        sample_tabnet_configs,
    ],
)
@pytest.mark.parametrize("n_trials", [0, -1])
def test_rejects_invalid_trial_count(sampler, n_trials):
    with pytest.raises(ValueError, match="n_trials"):
        sampler(n_trials=n_trials)


def test_ft_transformer_search_space_constraints():
    configs = sample_ft_transformer_configs()

    for config in configs:
        architecture = config["architecture"]
        training = config["training"]

        assert 1 <= architecture["n_blocks"] <= 6
        assert 64 <= architecture["d_block"] <= 512
        assert architecture["d_block"] % 8 == 0
        assert architecture["attention_n_heads"] == 8

        assert 0.0 <= architecture["attention_dropout"] <= 0.5
        assert 0.0 <= architecture["ffn_dropout"] <= 0.5
        assert 0.0 <= architecture["residual_dropout"] <= 0.5
        assert 2 / 3 <= architecture["ffn_d_hidden_multiplier"] <= 8 / 3

        assert 1e-5 <= training["learning_rate"] <= 1e-3
        assert 1e-6 <= training["weight_decay"] <= 1e-3
        assert training["batch_size"] in [64, 128, 256]
        assert training["patience"] == 40


def test_tabnet_search_space_constraints():
    configs = sample_tabnet_configs()

    for config in configs:
        architecture = config["architecture"]
        training = config["training"]

        assert architecture["n_d"] in [8, 16, 24, 32, 48, 64]
        assert architecture["n_a"] == architecture["n_d"]
        assert 3 <= architecture["n_steps"] <= 10
        assert 1.0 <= architecture["gamma"] <= 2.0
        assert 1e-5 <= architecture["lambda_sparse"] <= 1e-2
        assert 0.01 <= architecture["momentum"] <= 0.4
        assert architecture["mask_type"] in ["sparsemax", "entmax"]

        assert 1e-3 <= training["learning_rate"] <= 2e-2
        assert training["batch_size"] in [128, 256, 512]
        assert training["virtual_batch_size"] in [32, 64, 128]
        assert training["virtual_batch_size"] <= training["batch_size"]
        assert (
            training["batch_size"] % training["virtual_batch_size"]
            == 0
        )
        assert training["patience"] == 20


def test_returned_baseline_is_independent():
    configs = sample_ft_transformer_configs()

    configs[0]["architecture"]["n_blocks"] = 99

    fresh_configs = sample_ft_transformer_configs()

    assert fresh_configs[0]["architecture"]["n_blocks"] == 3