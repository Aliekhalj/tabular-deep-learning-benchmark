import pytest
import torch

from tabular_benchmark.models.mlp import MLPModel


@pytest.mark.parametrize(
    ("task", "output_dim", "expected_shape"),
    [
        ("classification", 3, (8, 3)),
        ("regression", 1, (8,)),
    ],
)
def test_mixed_features_forward(
    task,
    output_dim,
    expected_shape,
):
    model = MLPModel(
        n_cont_features=4,
        cat_cardinalities=[5, 8, 3],
        task=task,
        output_dim=output_dim,
    )

    x_cont = torch.randn(8, 4)
    x_cat = torch.tensor(
        [
            [0, 1, 2],
            [1, 2, 0],
            [2, 3, 1],
            [3, 4, 2],
            [4, 5, 0],
            [0, 6, 1],
            [1, 7, 2],
            [2, 0, 0],
        ],
        dtype=torch.long,
    )

    predictions = model(x_cont, x_cat)

    assert predictions.shape == expected_shape
    assert torch.isfinite(predictions).all()


def test_numerical_only_input():
    model = MLPModel(
        n_cont_features=4,
        cat_cardinalities=[],
        task="regression",
        output_dim=1,
    )

    predictions = model(torch.randn(8, 4), None)

    assert predictions.shape == (8,)


def test_categorical_only_input():
    model = MLPModel(
        n_cont_features=0,
        cat_cardinalities=[5, 8],
        task="classification",
        output_dim=3,
    )

    x_cat = torch.tensor(
        [[0, 1], [1, 2], [2, 3], [3, 4]],
        dtype=torch.long,
    )

    predictions = model(None, x_cat)

    assert predictions.shape == (4, 3)


def test_classification_backward():
    model = MLPModel(
        n_cont_features=3,
        cat_cardinalities=[5],
        task="classification",
        output_dim=2,
    )

    x_cont = torch.randn(8, 3)
    x_cat = torch.randint(0, 5, (8, 1))
    targets = torch.randint(0, 2, (8,))

    predictions = model(x_cont, x_cat)
    loss = torch.nn.functional.cross_entropy(
        predictions,
        targets,
    )

    loss.backward()

    assert torch.isfinite(loss)
    assert model.head.weight.grad is not None


def test_regression_backward():
    model = MLPModel(
        n_cont_features=3,
        cat_cardinalities=[5],
        task="regression",
        output_dim=1,
    )

    x_cont = torch.randn(8, 3)
    x_cat = torch.randint(0, 5, (8, 1))
    targets = torch.randn(8)

    predictions = model(x_cont, x_cat)
    loss = torch.nn.functional.mse_loss(
        predictions,
        targets,
    )

    loss.backward()

    assert torch.isfinite(loss)
    assert model.head.weight.grad is not None


@pytest.mark.parametrize(
    "kwargs",
    [
        {
            "n_cont_features": -1,
            "cat_cardinalities": [],
            "task": "regression",
            "output_dim": 1,
        },
        {
            "n_cont_features": 0,
            "cat_cardinalities": [],
            "task": "regression",
            "output_dim": 1,
        },
        {
            "n_cont_features": 2,
            "cat_cardinalities": [1],
            "task": "classification",
            "output_dim": 2,
        },
        {
            "n_cont_features": 2,
            "cat_cardinalities": [],
            "task": "unknown",
            "output_dim": 1,
        },
        {
            "n_cont_features": 2,
            "cat_cardinalities": [],
            "task": "regression",
            "output_dim": 2,
        },
    ],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        MLPModel(**kwargs)


def test_rejects_invalid_categorical_indices():
    model = MLPModel(
        n_cont_features=0,
        cat_cardinalities=[4],
        task="classification",
        output_dim=2,
    )

    x_cat = torch.tensor([[0], [4]], dtype=torch.long)

    with pytest.raises(ValueError, match="outside its cardinality"):
        model(None, x_cat)


def test_rejects_non_integer_categorical_input():
    model = MLPModel(
        n_cont_features=0,
        cat_cardinalities=[4],
        task="classification",
        output_dim=2,
    )

    x_cat = torch.tensor([[0.0], [1.0]])

    with pytest.raises(TypeError, match="torch.long"):
        model(None, x_cat)
