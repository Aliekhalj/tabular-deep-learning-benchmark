import math
import random
import copy
import json
from typing import Any, Callable
import numpy as np
from scipy.stats import lognorm, loguniform, randint, uniform
from sklearn.model_selection import ParameterSampler


Config = dict[str, Any]
ConfigSampler = Callable[[random.Random], Config]



def _config_key(config: Config) -> str:
    """Return a deterministic representation of a nested configuration."""
    return json.dumps(config, sort_keys=True, separators=(",", ":"))

def _log_uniform(
    rng: random.Random,
    low: float,
    high: float,
) -> float:
    return math.exp(rng.uniform(math.log(low), math.log(high)))


def _sample_unique(
    rng: random.Random,
    baseline: Config,
    sampler: ConfigSampler,
    n_trials: int,
) -> list[Config]:
    if n_trials < 1:
        raise ValueError("n_trials must be at least 1")

    trials = [copy.deepcopy(baseline)]
    seen = {_config_key(baseline)}

    attempts = 0
    max_attempts = n_trials * 100

    while len(trials) < n_trials:
        if attempts >= max_attempts:
            raise RuntimeError(
                "Could not generate enough unique configurations"
            )

        candidate = sampler(rng)
        key = _config_key(candidate)

        attempts += 1

        if key in seen:
            continue

        seen.add(key)
        trials.append(candidate)

    return trials


def sample_ft_transformer_configs(
    n_trials: int = 50,
    seed: int = 502,
) -> list[Config]:
    """Sample FT-Transformer configurations.

    Trial 1 is the baseline configuration.
    Remaining trials are sampled randomly.
    """
    rng = random.Random(seed)

    baseline = {
        "architecture": {
            "n_blocks": 3,
            "d_block": 192,
            "attention_n_heads": 8,
            "attention_dropout": 0.2,
            "ffn_d_hidden_multiplier": 1.3333333333,
            "ffn_dropout": 0.1,
            "ffn_activation": "ReGLU",
            "residual_dropout": 0.0,
        },
        "training": {
            "optimizer": "AdamW",
            "learning_rate": 0.0001,
            "weight_decay": 0.00001,
            "batch_size": 256,
            "patience": 40,
        },
    }

    def sampler(rng: random.Random) -> dict[str, Any]:
        return {
            "architecture": {
                "n_blocks": rng.randint(1, 6),
                "d_block": rng.choice(range(64, 513, 8)),
                "attention_n_heads": 8,
                "attention_dropout": rng.uniform(0.0, 0.5),
                "ffn_d_hidden_multiplier": rng.uniform(
                    2 / 3,
                    8 / 3,
                ),
                "ffn_dropout": rng.uniform(0.0, 0.5),
                "ffn_activation": "ReGLU",
                "residual_dropout": rng.uniform(0.0, 0.5),
            },
            "training": {
                "optimizer": "AdamW",
                "learning_rate": _log_uniform(
                    rng,
                    1e-5,
                    1e-3,
                ),
                "weight_decay": _log_uniform(
                    rng,
                    1e-6,
                    1e-3,
                ),
                "batch_size": rng.choice([64, 128, 256]),
                "patience": 40,
            },
        }

    return _sample_unique(
        rng,
        baseline,
        sampler,
        n_trials,
    )


def sample_tabnet_configs(
    n_trials: int = 50,
    seed: int = 502,
) -> list[dict[str, Any]]:
    """Sample TabNet configurations.

    Trial 1 is the baseline configuration.
    Remaining trials are sampled randomly.
    """
    rng = random.Random(seed)

    baseline = {
        "architecture": {
            "n_d": 8,
            "n_a": 8,
            "n_steps": 3,
            "gamma": 1.3,
            "n_independent": 2,
            "n_shared": 2,
            "lambda_sparse": 0.001,
            "momentum": 0.02,
            "epsilon": 1e-15,
            "mask_type": "sparsemax",
            "cat_emb_dim": 1,
        },
        "training": {
            "optimizer": "Adam",
            "learning_rate": 0.02,
            "batch_size": 256,
            "virtual_batch_size": 64,
            "patience": 20,
        },
    }

    def sampler(rng: random.Random) -> dict[str, Any]:
        batch_size = rng.choice([128, 256, 512])

        valid_virtual_sizes = [
            size
            for size in [32, 64, 128]
            if size <= batch_size and batch_size % size == 0
        ]

        n_d = rng.choice([8, 16, 24, 32, 48, 64])

        return {
            "architecture": {
                "n_d": n_d,
                "n_a": n_d,
                "n_steps": rng.randint(3, 10),
                "gamma": rng.uniform(1.0, 2.0),
                "n_independent": 2,
                "n_shared": 2,
                "lambda_sparse": _log_uniform(
                    rng,
                    1e-5,
                    1e-2,
                ),
                "momentum": rng.uniform(0.01, 0.4),
                "epsilon": 1e-15,
                "mask_type": rng.choice(
                    ["sparsemax", "entmax"],
                ),
                "cat_emb_dim": 1,
            },
            "training": {
                "optimizer": "Adam",
                "learning_rate": _log_uniform(
                    rng,
                    1e-3,
                    2e-2,
                ),
                "batch_size": batch_size,
                "virtual_batch_size": rng.choice(
                    valid_virtual_sizes,
                ),
                "patience": 20,
            },
        }

    return _sample_unique(
        rng,
        baseline,
        sampler,
        n_trials,
    )

def sample_mlp_configs(
    n_trials: int = 50,
    seed: int = 502,
) -> list[Config]:
    """Sample PyTorch MLP configurations.

    Trial 1 is the default configuration.
    Remaining trials are sampled randomly.
    """
    rng = random.Random(seed)

    baseline = {
        "architecture": {
            "hidden_dims": (256, 128),
            "dropout": 0.1,
            "embedding_dim_cap": 32,
        },
        "training": {
            "learning_rate": 1e-3,
            "weight_decay": 1e-5,
            "batch_size": 256,
        },
    }

    def sampler(rng: random.Random) -> Config:
        n_layers = rng.randint(1, 8)
        width = rng.randint(16, 1024)

        return {
            "architecture": {
                "hidden_dims": (width,) * n_layers,
                "dropout": rng.uniform(0.0, 0.5),
                "embedding_dim_cap": rng.choice([4, 8, 16, 32, 64]),
            },
            "training": {
                "learning_rate": _log_uniform(
                    rng,
                    1e-5,
                    1e-3,
                ),
                "weight_decay": rng.choice([
                    0.0,
                    _log_uniform(rng, 1e-6, 1e-3),
                ]),
                "batch_size": rng.choice([64, 128, 256]),
            },
        }

    return _sample_unique(
        rng,
        baseline,
        sampler,
        n_trials,
    )



class LogUniformInt:
    """Integer-valued log-uniform distribution."""

    def __init__(self, low: float, high: float):
        if low <= 0 or high <= low:
            raise ValueError("Require 0 < low < high.")

        self.low = low
        self.high = high

    def rvs(self, random_state=None) -> int:
        value = loguniform.rvs(
            self.low,
            self.high,
            random_state=random_state,
        )
        return int(np.rint(value))


def _weighted_list(values: list, weights: list[float]) -> list:
    """Represent categorical probabilities using repeated list entries."""
    if len(values) != len(weights):
        raise ValueError("values and weights must have equal lengths.")

    if not np.isclose(sum(weights), 1.0):
        raise ValueError("weights must sum to 1.")

    expanded = []

    for value, weight in zip(values, weights):
        count = round(weight / 0.05)

        if not np.isclose(count * 0.05, weight):
            raise ValueError("Weights must be multiples of 0.05.")

        expanded.extend([value] * count)

    return expanded


def get_baseline_search_space(
    model_name: str,
    task: str,
) -> dict:
    """Return the original benchmark hyperparameter search space."""
    if task not in {"classification", "regression"}:
        raise ValueError(
            "task must be either 'classification' or 'regression'."
        )

    if model_name == "RandomForest":
        space = {
            "max_depth": _weighted_list(
                [None, 2, 3, 4],
                [0.70, 0.10, 0.10, 0.10],
            ),
            "n_estimators": LogUniformInt(9.5, 3000.5),
            "max_features": [
                "sqrt",
                "sqrt",
                "log2",
                None,
                0.1,
                0.2,
                0.3,
                0.4,
                0.5,
                0.6,
                0.7,
                0.8,
                0.9,
            ],
            "min_samples_split": _weighted_list(
                [2, 3],
                [0.95, 0.05],
            ),
            "min_samples_leaf": LogUniformInt(1.5, 50.5),
            "bootstrap": [True, False],
            "min_impurity_decrease": _weighted_list(
                [0.0, 0.01, 0.02, 0.05],
                [0.85, 0.05, 0.05, 0.05],
            ),
            "criterion": (
                ["gini", "entropy"]
                if task == "classification"
                else ["squared_error", "absolute_error"]
            ),
        }

    elif model_name == "GBT":
        space = {
            "learning_rate": lognorm(
                s=np.log(10),
                scale=0.01,
            ),
            "subsample": uniform(loc=0.5, scale=0.5),
            "n_estimators": LogUniformInt(10.5, 1000.5),
            "criterion": ["friedman_mse", "squared_error"],
            "max_depth": _weighted_list(
                [None, 2, 3, 4, 5],
                [0.10, 0.10, 0.60, 0.10, 0.10],
            ),
            "min_samples_split": _weighted_list(
                [2, 3],
                [0.95, 0.05],
            ),
            "min_samples_leaf": LogUniformInt(1.5, 50.5),
            "min_impurity_decrease": _weighted_list(
                [0.0, 0.01, 0.02, 0.05],
                [0.85, 0.05, 0.05, 0.05],
            ),
            "max_leaf_nodes": _weighted_list(
                [None, 5, 10, 15],
                [0.85, 0.05, 0.05, 0.05],
            ),
            "loss": (
                ["log_loss", "exponential"]
                if task == "classification"
                else ["squared_error", "absolute_error", "huber"]
            ),
        }

    elif model_name == "XGBoost":
        space = {
            "max_depth": randint(1, 12),
            "n_estimators": list(range(100, 6001, 200)),
            "min_child_weight": LogUniformInt(1, 100),
            "subsample": uniform(loc=0.5, scale=0.5),
            "learning_rate": loguniform(1e-5, 0.7),
            "colsample_bylevel": uniform(loc=0.5, scale=0.5),
            "colsample_bytree": uniform(loc=0.5, scale=0.5),
            "gamma": loguniform(1e-8, 7),
            "reg_lambda": loguniform(1, 4),
            "reg_alpha": loguniform(1e-8, 1e2),
        }

    else:
        raise ValueError(
            f"Unsupported baseline model: {model_name!r}."
        )

    return space



def sample_baseline_configs(
    model_name: str,
    task: str,
    n_trials: int = 50,
    seed: int = 502,
) -> list[dict]:
    """Generate reproducible baseline configurations.

    All trials are sampled from the original benchmark search space.
    """
    if n_trials < 1:
        raise ValueError("n_trials must be at least 1.")

    space = get_baseline_search_space(model_name, task)

    configs = list(
        ParameterSampler(
            space,
            n_iter=n_trials,
            random_state=seed,
        )
    )

    # Convert NumPy scalar values into native Python values.
    configs = [
        {
            key: (
                value.item()
                if isinstance(value, np.generic)
                else value
            )
            for key, value in config.items()
        }
        for config in configs
    ]

    return configs
