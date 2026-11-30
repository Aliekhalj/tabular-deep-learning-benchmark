import numpy as np
import pytest
import torch

from tabular_benchmark.models.ft_transformer import FTTransformerModel
from tabular_benchmark.training.ft_transformer import FTTransformerTrainer


@pytest.fixture
def classification_data():
    generator = torch.Generator().manual_seed(42)

    X_train = torch.randn(128, 4, generator=generator)
    y_train = (X_train[:, 0] + X_train[:, 1] > 0).long()

    X_val = torch.randn(32, 4, generator=generator)
    y_val = (X_val[:, 0] + X_val[:, 1] > 0).long()

    return X_train, y_train, X_val, y_val


@pytest.fixture
def regression_data():
    generator = torch.Generator().manual_seed(42)

    X_train = torch.randn(128, 4, generator=generator)
    y_train = (
        2 * X_train[:, 0] - 3 * X_train[:, 1]
    )

    X_val = torch.randn(32, 4, generator=generator)
    y_val = (
        2 * X_val[:, 0] - 3 * X_val[:, 1]
    )

    return X_train, y_train, X_val, y_val


def make_model(task, output_dim):
    return FTTransformerModel(
        n_cont_features=4,
        cat_cardinalities=[],
        task=task,
        output_dim=output_dim,
        architecture={
            "n_blocks": 1,
            "d_block": 32,
            "attention_n_heads": 4,
            "attention_dropout": 0.0,
            "ffn_d_hidden_multiplier": 1.0,
            "ffn_dropout": 0.0,
            "residual_dropout": 0.0,
        },
    )


def test_classification_training(classification_data):
    X_train, y_train, X_val, y_val = classification_data

    model = make_model("classification", 2)

    trainer = FTTransformerTrainer(
        model=model,
        task="classification",
        training_config={
            "max_epochs": 3,
            "batch_size": 32,
            "early_stopping": False,
        },
        device="cpu",
    )

    result = trainer.fit(
        X_train_num=X_train,
        X_train_cat=None,
        y_train=y_train,
        X_val_num=X_val,
        X_val_cat=None,
        y_val=y_val,
    )

    assert result.epochs_trained == 3
    assert 1 <= result.best_epoch <= 3
    assert np.isfinite(result.best_validation_loss)
    assert len(result.history["train_loss"]) == 3
    assert len(result.history["val_loss"]) == 3


def test_regression_training(regression_data):
    X_train, y_train, X_val, y_val = regression_data

    model = make_model("regression", 1)

    trainer = FTTransformerTrainer(
        model=model,
        task="regression",
        training_config={
            "max_epochs": 3,
            "batch_size": 32,
            "early_stopping": False,
        },
        device="cpu",
    )

    result = trainer.fit(
        X_train_num=X_train,
        X_train_cat=None,
        y_train=y_train,
        X_val_num=X_val,
        X_val_cat=None,
        y_val=y_val,
    )

    assert result.epochs_trained == 3
    assert np.isfinite(result.best_validation_loss)


def test_categorical_only_training():
    X_train = torch.randint(0, 4, (64, 3))
    y_train = (X_train[:, 0] > 1).long()

    X_val = torch.randint(0, 4, (16, 3))
    y_val = (X_val[:, 0] > 1).long()

    model = FTTransformerModel(
        n_cont_features=0,
        cat_cardinalities=[4, 4, 4],
        task="classification",
        output_dim=2,
        architecture={
            "n_blocks": 1,
            "d_block": 32,
            "attention_n_heads": 4,
            "attention_dropout": 0.0,
            "ffn_d_hidden_multiplier": 1.0,
            "ffn_dropout": 0.0,
            "residual_dropout": 0.0,
        },
    )

    trainer = FTTransformerTrainer(
        model=model,
        task="classification",
        training_config={
            "max_epochs": 2,
            "batch_size": 16,
        },
        device="cpu",
    )

    result = trainer.fit(
        X_train_num=None,
        X_train_cat=X_train,
        y_train=y_train,
        X_val_num=None,
        X_val_cat=X_val,
        y_val=y_val,
    )

    assert result.epochs_trained == 2


def test_early_stopping():
    X_train = torch.randn(64, 4)
    y_train = (X_train[:, 0] > 0).long()

    X_val = torch.randn(32, 4)
    y_val = (X_val[:, 0] > 0).long()

    model = make_model("classification", 2)

    trainer = FTTransformerTrainer(
        model=model,
        task="classification",
        training_config={
            "max_epochs": 20,
            "batch_size": 32,
            "early_stopping": True,
            "patience": 2,
            "min_delta": 1e6,
        },
        device="cpu",
    )

    result = trainer.fit(
        X_train_num=X_train,
        X_train_cat=None,
        y_train=y_train,
        X_val_num=X_val,
        X_val_cat=None,
        y_val=y_val,
    )

    assert result.epochs_trained == 3
    assert result.best_epoch == 1


def test_invalid_task():
    with pytest.raises(ValueError, match="task"):
        FTTransformerTrainer(
            model=make_model("classification", 2),
            task="invalid",
            device="cpu",
        )


def test_invalid_training_config():
    with pytest.raises(ValueError, match="max_epochs"):
        FTTransformerTrainer(
            model=make_model("classification", 2),
            task="classification",
            training_config={"max_epochs": 0},
            device="cpu",
        )


def test_mismatched_feature_types(classification_data):
    X_train, y_train, X_val, y_val = classification_data

    trainer = FTTransformerTrainer(
        model=make_model("classification", 2),
        task="classification",
        training_config={"max_epochs": 1},
        device="cpu",
    )

    with pytest.raises(ValueError, match="must match"):
        trainer.fit(
            X_train_num=X_train,
            X_train_cat=None,
            y_train=y_train,
            X_val_num=None,
            X_val_cat=torch.ones(32, 1, dtype=torch.long),
            y_val=y_val,
        )

def test_mismatched_numerical_feature_dimensions(classification_data):
    X_train, y_train, X_val, y_val = classification_data

    trainer = FTTransformerTrainer(
        model=make_model("classification", 2),
        task="classification",
        training_config={"max_epochs": 1},
        device="cpu",
    )

    with pytest.raises(
        ValueError,
        match="numerical feature dimensions must match",
    ):
        trainer.fit(
            X_train_num=X_train,
            X_train_cat=None,
            y_train=y_train,
            X_val_num=X_val[:, :3],
            X_val_cat=None,
            y_val=y_val,
        )

def test_mismatched_categorical_feature_dimensions():
    X_train_num = torch.randn(64, 4)
    X_train_cat = torch.randint(0, 4, (64, 3))
    y_train = (X_train_num[:, 0] > 0).long()

    X_val_num = torch.randn(16, 4)
    X_val_cat = torch.randint(0, 4, (16, 2))
    y_val = (X_val_num[:, 0] > 0).long()

    model = FTTransformerModel(
        n_cont_features=4,
        cat_cardinalities=[4, 4, 4],
        task="classification",
        output_dim=2,
        architecture={
            "n_blocks": 1,
            "d_block": 32,
            "attention_n_heads": 4,
            "attention_dropout": 0.0,
            "ffn_d_hidden_multiplier": 1.0,
            "ffn_dropout": 0.0,
            "residual_dropout": 0.0,
        },
    )

    trainer = FTTransformerTrainer(
        model=model,
        task="classification",
        training_config={"max_epochs": 1},
        device="cpu",
    )

    with pytest.raises(
        ValueError,
        match="categorical feature dimensions must match",
    ):
        trainer.fit(
            X_train_num=X_train_num,
            X_train_cat=X_train_cat,
            y_train=y_train,
            X_val_num=X_val_num,
            X_val_cat=X_val_cat,
            y_val=y_val,
        )


def test_fixed_epoch_classification_training(classification_data):
    X_train, y_train, _, _ = classification_data

    model = make_model("classification", 2)
    trainer = FTTransformerTrainer(
        model=model,
        task="classification",
        training_config={
            "max_epochs": 3,
            "batch_size": 32,
            "early_stopping": True,
        },
        device="cpu",
    )

    initial_parameter = next(model.parameters()).detach().clone()

    original_step = trainer.optimizer.step
    optimizer_steps = []

    def counted_step(*args, **kwargs):
        optimizer_steps.append(1)
        return original_step(*args, **kwargs)

    trainer.optimizer.step = counted_step

    result = trainer.fit_fixed_epochs(
        X_train_num=X_train,
        X_train_cat=None,
        y_train=y_train,
    )

    assert result is model
    assert len(optimizer_steps) == 3 * 4
    assert not torch.equal(
        initial_parameter,
        next(model.parameters()).detach(),
    )


def test_fixed_epoch_regression_training(regression_data):
    X_train, y_train, _, _ = regression_data

    model = make_model("regression", 1)
    trainer = FTTransformerTrainer(
        model=model,
        task="regression",
        training_config={
            "max_epochs": 2,
            "batch_size": 32,
        },
        device="cpu",
    )

    original_step = trainer.optimizer.step
    optimizer_steps = []

    def counted_step(*args, **kwargs):
        optimizer_steps.append(1)
        return original_step(*args, **kwargs)

    trainer.optimizer.step = counted_step

    result = trainer.fit_fixed_epochs(
        X_train_num=X_train,
        X_train_cat=None,
        y_train=y_train,
    )

    assert result is model
    assert len(optimizer_steps) == 2 * 4
