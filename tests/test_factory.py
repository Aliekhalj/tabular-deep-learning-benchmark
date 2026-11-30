import pytest

from tabular_benchmark.models.ft_transformer import FTTransformerModel
from tabular_benchmark.models.tabnet import TabNetModel
from tabular_benchmark.training.factory import build_model


@pytest.fixture
def ft_config():
    return {
        "architecture": {
            "n_blocks": 1,
            "d_block": 32,
            "attention_n_heads": 4,
            "attention_dropout": 0.2,
            "ffn_d_hidden_multiplier": 1.3333333333,
            "ffn_dropout": 0.1,
            "residual_dropout": 0.0,
        },
        "training": {
            "learning_rate": 0.0001,
            "weight_decay": 0.00001,
        },
    }


@pytest.fixture
def tabnet_config():
    return {
        "architecture": {
            "n_d": 8,
            "n_a": 8,
            "n_steps": 3,
        },
        "training": {
            "batch_size": 32,
            "virtual_batch_size": 16,
            "patience": 5,
        },
    }


def test_build_ft_transformer(ft_config):
    model = build_model(
        "ft_transformer",
        "classification",
        n_cont_features=4,
        cat_cardinalities=(3, 5),
        cat_idxs=(),
        cat_dims=(),
        output_dim=2,
        model_config=ft_config,
    )

    assert isinstance(model, FTTransformerModel)
    assert model.task == "classification"


def test_build_ft_transformer_regression(ft_config):
    model = build_model(
        "ft_transformer",
        "regression",
        n_cont_features=4,
        cat_cardinalities=(),
        cat_idxs=(),
        cat_dims=(),
        output_dim=1,
        model_config=ft_config,
    )

    assert isinstance(model, FTTransformerModel)
    assert model.task == "regression"


def test_build_tabnet(tabnet_config):
    model = build_model(
        "tabnet",
        "classification",
        n_cont_features=4,
        cat_cardinalities=(),
        cat_idxs=(1, 3),
        cat_dims=(3, 5),
        output_dim=2,
        model_config=tabnet_config,
        seed=123,
        device_name="cpu",
    )

    assert isinstance(model, TabNetModel)
    assert model.task == "classification"


def test_build_tabnet_regression(tabnet_config):
    model = build_model(
        "tabnet",
        "regression",
        n_cont_features=4,
        cat_cardinalities=(),
        cat_idxs=(),
        cat_dims=(),
        output_dim=1,
        model_config=tabnet_config,
        device_name="cpu",
    )

    assert isinstance(model, TabNetModel)
    assert model.task == "regression"


@pytest.mark.parametrize("model_name", ["unknown", "", "mlp"])
def test_unsupported_model(model_name, ft_config):
    with pytest.raises(ValueError, match="Unsupported model"):
        build_model(
            model_name,
            "classification",
            n_cont_features=4,
            cat_cardinalities=(),
            cat_idxs=(),
            cat_dims=(),
            output_dim=2,
            model_config=ft_config,
        )


@pytest.mark.parametrize("task", ["unknown", "", "binary"])
def test_unsupported_task(task, ft_config):
    with pytest.raises(ValueError, match="task must be"):
        build_model(
            "ft_transformer",
            task,
            n_cont_features=4,
            cat_cardinalities=(),
            cat_idxs=(),
            cat_dims=(),
            output_dim=2,
            model_config=ft_config,
        )
