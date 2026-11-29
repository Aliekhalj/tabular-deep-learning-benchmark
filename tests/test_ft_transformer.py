import pytest
import torch

from tabular_benchmark.models.ft_transformer import FTTransformerModel


@pytest.fixture
def numerical_classification_model():
    return FTTransformerModel(
        n_cont_features=5,
        cat_cardinalities=[],
        task="classification",
        output_dim=3,
    )


@pytest.fixture
def numerical_regression_model():
    return FTTransformerModel(
        n_cont_features=5,
        cat_cardinalities=[],
        task="regression",
        output_dim=1,
    )


@pytest.fixture
def mixed_classification_model():
    return FTTransformerModel(
        n_cont_features=3,
        cat_cardinalities=[4, 6],
        task="classification",
        output_dim=2,
    )


def test_numerical_classification_output_shape(
    numerical_classification_model,
):
    x_cont = torch.randn(8, 5)

    output = numerical_classification_model(x_cont, None)

    assert output.shape == (8, 3)


def test_numerical_regression_output_shape(
    numerical_regression_model,
):
    x_cont = torch.randn(8, 5)

    output = numerical_regression_model(x_cont, None)

    assert output.shape == (8,)


def test_mixed_classification_output_shape(
    mixed_classification_model,
):
    x_cont = torch.randn(8, 3)
    x_cat = torch.stack(
        [
            torch.randint(0, 4, (8,)),
            torch.randint(0, 6, (8,)),
        ],
        dim=1,
    )

    output = mixed_classification_model(x_cont, x_cat)

    assert output.shape == (8, 2)


def test_forward_backward_classification(
    numerical_classification_model,
):
    x_cont = torch.randn(8, 5)
    targets = torch.randint(0, 3, (8,))

    output = numerical_classification_model(x_cont, None)
    loss = torch.nn.functional.cross_entropy(output, targets)

    loss.backward()

    assert loss.item() > 0
    assert numerical_classification_model.head.weight.grad is not None


def test_forward_backward_regression(
    numerical_regression_model,
):
    x_cont = torch.randn(8, 5)
    targets = torch.randn(8)

    output = numerical_regression_model(x_cont, None)
    loss = torch.nn.functional.mse_loss(output, targets)

    loss.backward()

    assert loss.item() > 0
    assert numerical_regression_model.head.weight.grad is not None


def test_optimizer_contains_all_parameters(
    numerical_classification_model,
):
    optimizer = numerical_classification_model.make_optimizer()

    optimized_parameters = {
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group["params"]
    }

    model_parameters = {
        id(parameter)
        for parameter in numerical_classification_model.parameters()
    }

    assert optimized_parameters == model_parameters


def test_optimizer_preserves_zero_weight_decay_group(
    numerical_classification_model,
):
    optimizer = numerical_classification_model.make_optimizer()

    assert len(optimizer.param_groups) == 2
    assert optimizer.param_groups[0]["weight_decay"] == 1e-5
    assert optimizer.param_groups[1]["weight_decay"] == 0.0


def test_custom_optimizer_hyperparameters(
    numerical_classification_model,
):
    optimizer = numerical_classification_model.make_optimizer(
        learning_rate=5e-4,
        weight_decay=1e-4,
    )

    assert optimizer.param_groups[0]["lr"] == 5e-4
    assert optimizer.param_groups[0]["weight_decay"] == 1e-4
    assert optimizer.param_groups[1]["weight_decay"] == 0.0


def test_invalid_task():
    with pytest.raises(ValueError, match="task"):
        FTTransformerModel(
            n_cont_features=5,
            cat_cardinalities=[],
            task="clustering",
            output_dim=3,
        )


def test_no_input_features():
    with pytest.raises(ValueError, match="At least one input feature"):
        FTTransformerModel(
            n_cont_features=0,
            cat_cardinalities=[],
            task="classification",
            output_dim=2,
        )


def test_invalid_categorical_cardinality():
    with pytest.raises(ValueError, match="cardinalities"):
        FTTransformerModel(
            n_cont_features=3,
            cat_cardinalities=[1, 4],
            task="classification",
            output_dim=2,
        )


def test_invalid_regression_output_dimension():
    with pytest.raises(ValueError, match="Regression output_dim"):
        FTTransformerModel(
            n_cont_features=3,
            cat_cardinalities=[],
            task="regression",
            output_dim=2,
        )


def test_invalid_numerical_input_shape(
    numerical_classification_model,
):
    x_cont = torch.randn(8, 4)

    with pytest.raises(ValueError, match="Expected x_cont shape"):
        numerical_classification_model(x_cont, None)


def test_empty_categorical_tensor_rejected(
    numerical_classification_model,
):
    x_cont = torch.randn(8, 5)
    x_cat = torch.empty((8, 0), dtype=torch.long)

    with pytest.raises(ValueError, match="x_cat must be None"):
        numerical_classification_model(x_cont, x_cat)


def test_mismatched_batch_sizes(mixed_classification_model):
    x_cont = torch.randn(8, 3)
    x_cat = torch.randint(0, 4, (7, 2))

    with pytest.raises(ValueError, match="batch sizes must match"):
        mixed_classification_model(x_cont, x_cat)


def test_invalid_optimizer_learning_rate(
    numerical_classification_model,
):
    with pytest.raises(ValueError, match="learning_rate"):
        numerical_classification_model.make_optimizer(
            learning_rate=0,
        )


def test_invalid_optimizer_weight_decay(
    numerical_classification_model,
):
    with pytest.raises(ValueError, match="weight_decay"):
        numerical_classification_model.make_optimizer(
            weight_decay=-1,
        )


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is not available",
)
def test_cuda_forward_backward():
    device = torch.device("cuda")

    model = FTTransformerModel(
        n_cont_features=5,
        cat_cardinalities=[],
        task="classification",
        output_dim=3,
    ).to(device)

    x_cont = torch.randn(8, 5, device=device)
    targets = torch.randint(0, 3, (8,), device=device)

    output = model(x_cont, None)
    loss = torch.nn.functional.cross_entropy(output, targets)

    loss.backward()

    assert output.device.type == "cuda"
    assert model.head.weight.grad is not None


def test_mixed_regression_output_shape():
    model = FTTransformerModel(
        n_cont_features=3,
        cat_cardinalities=[4, 6],
        task="regression",
        output_dim=1,
    )

    x_cont = torch.randn(8, 3)
    x_cat = torch.stack(
        [
            torch.randint(0, 4, (8,)),
            torch.randint(0, 6, (8,)),
        ],
        dim=1,
    )

    output = model(x_cont, x_cat)

    assert output.shape == (8,)


def test_categorical_only_classification_output_shape():
    model = FTTransformerModel(
        n_cont_features=0,
        cat_cardinalities=[4, 6],
        task="classification",
        output_dim=3,
    )

    x_cat = torch.stack(
        [
            torch.randint(0, 4, (8,)),
            torch.randint(0, 6, (8,)),
        ],
        dim=1,
    )

    output = model(None, x_cat)

    assert output.shape == (8, 3)


def test_categorical_only_regression_output_shape():
    model = FTTransformerModel(
        n_cont_features=0,
        cat_cardinalities=[4, 6],
        task="regression",
        output_dim=1,
    )

    x_cat = torch.stack(
        [
            torch.randint(0, 4, (8,)),
            torch.randint(0, 6, (8,)),
        ],
        dim=1,
    )

    output = model(None, x_cat)

    assert output.shape == (8,)
