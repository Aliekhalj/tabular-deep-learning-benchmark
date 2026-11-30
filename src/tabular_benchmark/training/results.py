
from dataclasses import dataclass
from typing import Any


@dataclass
class TrainingResult:
    """Common output produced by a model trainer."""

    model: Any
    best_epoch: int
    best_validation_loss: float
    epochs_trained: int
    history: dict[str, list[float]]
