from typing import Any, Mapping

from tabular_benchmark.models.ft_transformer import FTTransformerModel
from tabular_benchmark.models.tabnet import TabNetModel


def build_model(
    model_name: str,
    task: str,
    *,
    n_cont_features: int,
    cat_cardinalities: tuple[int, ...],
    cat_idxs: tuple[int, ...],
    cat_dims: tuple[int, ...],
    output_dim: int,
    model_config: Mapping[str, Any],
    seed: int = 42,
    device_name: str = "auto",
) -> Any:
    """Construct a configured tabular model.

    Args:
        model_name: Model identifier ('ft_transformer' or 'tabnet').
        task: Either 'classification' or 'regression'.
        n_cont_features: Number of numerical features.
        cat_cardinalities: FT-Transformer categorical cardinalities.
        cat_idxs: TabNet categorical feature indices.
        cat_dims: TabNet categorical cardinalities.
        output_dim: Number of model outputs.
        model_config: Parsed model-specific TOML configuration.
        seed: Random seed passed to TabNet.
        device_name: Device passed to TabNet ('auto', 'cpu', or 'cuda').

    Returns:
        An initialized model, not yet trained.

    Raises:
        ValueError: If the model name or task is unsupported.
    """
    if task not in {"classification", "regression"}:
        raise ValueError(
            "task must be either 'classification' or 'regression'"
        )

    architecture = dict(model_config.get("architecture", {}))

    if model_name == "ft_transformer":
        return FTTransformerModel(
            n_cont_features=n_cont_features,
            cat_cardinalities=cat_cardinalities,
            task=task,
            output_dim=output_dim,
            architecture=architecture,
        )

    if model_name == "tabnet":
        training = dict(model_config.get("training", {}))

        return TabNetModel(
            task=task,
            cat_idxs=cat_idxs,
            cat_dims=cat_dims,
            architecture=architecture,
            training=training,
            seed=seed,
            device_name=device_name,
        )

    raise ValueError(
        f"Unsupported model: {model_name!r}. "
        "Expected 'ft_transformer' or 'tabnet'."
    )
