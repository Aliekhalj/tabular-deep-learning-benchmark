from typing import Any

import torch
from torch import nn
from rtdl_revisiting_models import FTTransformer


class FTTransformerModel(nn.Module):
    """Task-specific FT-Transformer for classification and regression."""

    def __init__(
        self,
        *,
        n_cont_features: int,
        cat_cardinalities: list[int],
        task: str,
        output_dim: int,
        architecture: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()

        if task not in {"classification", "regression"}:
            raise ValueError(
                "task must be either 'classification' or 'regression'"
            )

        if n_cont_features < 0:
            raise ValueError("n_cont_features cannot be negative")

        if n_cont_features == 0 and not cat_cardinalities:
            raise ValueError("At least one input feature is required")

        if any(cardinality < 2 for cardinality in cat_cardinalities):
            raise ValueError(
                "Categorical cardinalities must be at least 2"
            )

        if output_dim < 1:
            raise ValueError("output_dim must be positive")

        if task == "regression" and output_dim != 1:
            raise ValueError("Regression output_dim must be 1")

        self.task = task
        self.n_cont_features = n_cont_features
        self.cat_cardinalities = cat_cardinalities
        self.output_dim = output_dim

        backbone_kwargs = (
            FTTransformer.get_default_kwargs(n_blocks=3)
            if architecture is None
            else architecture.copy()
        )

        # The backbone returns its internal representation.
        backbone_kwargs["d_out"] = None

        self.backbone = FTTransformer(
            n_cont_features=n_cont_features,
            cat_cardinalities=cat_cardinalities,
            **backbone_kwargs,
        )

        d_block = backbone_kwargs["d_block"]

        self.head = nn.Linear(d_block, output_dim)

    def forward(
        self,
        x_cont: torch.Tensor | None,
        x_cat: torch.Tensor | None,
    ) -> torch.Tensor:
        if self.n_cont_features == 0:
            if x_cont is not None:
                raise ValueError("x_cont must be None for categorical-only input")
        else:
            if x_cont is None:
                raise ValueError("x_cont cannot be None")
            if x_cont.ndim != 2 or x_cont.shape[1] != self.n_cont_features:
                raise ValueError(
                    f"Expected x_cont shape (batch, {self.n_cont_features})"
                )

        if not self.cat_cardinalities:
            if x_cat is not None:
                raise ValueError("x_cat must be None when there are no categorical features")
        else:
            if x_cat is None:
                raise ValueError("x_cat cannot be None")
            if x_cat.ndim != 2 or x_cat.shape[1] != len(self.cat_cardinalities):
                raise ValueError(
                    f"Expected x_cat shape (batch, {len(self.cat_cardinalities)})"
                )

        if x_cont is not None and x_cat is not None:
            if x_cont.shape[0] != x_cat.shape[0]:
                raise ValueError("Numerical and categorical batch sizes must match")

        representation = self.backbone(x_cont, x_cat)
        predictions = self.head(representation)

        if self.task == "regression":
            return predictions.squeeze(-1)

        return predictions

    def make_optimizer(
        self,
        *,
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-5,
    ) -> torch.optim.AdamW:
        """Create AdamW while preserving the backbone's parameter groups."""

        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")

        if weight_decay < 0:
            raise ValueError("weight_decay cannot be negative")

        parameter_groups = self.backbone.make_parameter_groups()

        # Add the task-specific prediction head to the main group.
        parameter_groups[0]["params"].extend(self.head.parameters())

        # Configure the main group's weight decay.
        parameter_groups[0]["weight_decay"] = weight_decay

        return torch.optim.AdamW(
            parameter_groups,
            lr=learning_rate,
        )
