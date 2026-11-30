from typing import Any

import torch
from torch import nn


class MLPModel(nn.Module):
    """Feed-forward MLP for mixed numerical and categorical tabular data."""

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
                "task must be either 'classification' or 'regression'."
            )

        if n_cont_features < 0:
            raise ValueError("n_cont_features cannot be negative.")

        if n_cont_features == 0 and not cat_cardinalities:
            raise ValueError("At least one input feature is required.")

        if any(cardinality < 2 for cardinality in cat_cardinalities):
            raise ValueError(
                "Categorical cardinalities must be at least 2."
            )

        if output_dim < 1:
            raise ValueError("output_dim must be positive.")

        if task == "regression" and output_dim != 1:
            raise ValueError("Regression output_dim must be 1.")

        config = architecture or {}

        hidden_dims = tuple(config.get("hidden_dims", (256, 128)))
        dropout = float(config.get("dropout", 0.1))
        embedding_dim_cap = int(config.get("embedding_dim_cap", 32))

        if not hidden_dims or any(
            not isinstance(dim, int) or dim < 1
            for dim in hidden_dims
        ):
            raise ValueError(
                "hidden_dims must contain positive integers."
            )

        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")

        if embedding_dim_cap < 1:
            raise ValueError("embedding_dim_cap must be positive.")

        self.task = task
        self.n_cont_features = n_cont_features
        self.cat_cardinalities = list(cat_cardinalities)
        self.output_dim = output_dim

        self.embeddings = nn.ModuleList()

        embedding_dims = []

        for cardinality in self.cat_cardinalities:
            embedding_dim = min(
                embedding_dim_cap,
                max(2, (cardinality + 1) // 2),
            )

            embedding_dims.append(embedding_dim)

            self.embeddings.append(
                nn.Embedding(
                    num_embeddings=cardinality,
                    embedding_dim=embedding_dim,
                )
            )

        input_dim = n_cont_features + sum(embedding_dims)

        layers: list[nn.Module] = []

        for hidden_dim in hidden_dims:
            layers.extend(
                [
                    nn.Linear(input_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ]
            )

            input_dim = hidden_dim

        self.backbone = nn.Sequential(*layers)
        self.head = nn.Linear(input_dim, output_dim)

    def forward(
        self,
        x_cont: torch.Tensor | None,
        x_cat: torch.Tensor | None,
    ) -> torch.Tensor:
        if self.n_cont_features == 0:
            if x_cont is not None:
                raise ValueError(
                    "x_cont must be None for categorical-only input."
                )
        else:
            if x_cont is None:
                raise ValueError("x_cont cannot be None.")

            if (
                x_cont.ndim != 2
                or x_cont.shape[1] != self.n_cont_features
            ):
                raise ValueError(
                    f"Expected x_cont shape (batch, {self.n_cont_features})."
                )

        if not self.cat_cardinalities:
            if x_cat is not None:
                raise ValueError(
                    "x_cat must be None when there are no categorical features."
                )
        else:
            if x_cat is None:
                raise ValueError("x_cat cannot be None.")

            if (
                x_cat.ndim != 2
                or x_cat.shape[1] != len(self.cat_cardinalities)
            ):
                raise ValueError(
                    "Unexpected number of categorical features."
                )

            if x_cat.dtype != torch.long:
                raise TypeError("x_cat must have dtype torch.long.")

            if x_cat.shape[0] == 0:
                raise ValueError("Input batch cannot be empty.")

            if any(
                torch.any(x_cat[:, index] < 0)
                or torch.any(x_cat[:, index] >= cardinality)
                for index, cardinality in enumerate(
                    self.cat_cardinalities
                )
            ):
                raise ValueError(
                    "Categorical input contains an index outside its cardinality."
                )

        if x_cont is not None and x_cat is not None:
            if x_cont.shape[0] != x_cat.shape[0]:
                raise ValueError(
                    "Numerical and categorical batch sizes must match."
                )

        if x_cont is not None and not torch.is_floating_point(x_cont):
            raise TypeError("x_cont must have a floating-point dtype.")

        features = []

        if x_cont is not None:
            features.append(x_cont)

        if x_cat is not None:
            embedded = [
                embedding(x_cat[:, index])
                for index, embedding in enumerate(self.embeddings)
            ]

            features.extend(embedded)

        representation = torch.cat(features, dim=1)
        representation = self.backbone(representation)

        predictions = self.head(representation)

        if self.task == "regression":
            return predictions.squeeze(-1)

        return predictions
