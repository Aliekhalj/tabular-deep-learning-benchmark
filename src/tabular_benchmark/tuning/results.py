from dataclasses import dataclass, field
from typing import Any


@dataclass
class TrialResult:
    """Results from one hyperparameter configuration."""

    trial_number: int
    config: dict[str, Any]
    status: str

    # Neural-network training diagnostics.
    best_epoch: int | None = None
    best_validation_loss: float | None = None
    epochs_trained: int = 0
    history: dict[str, list[float]] = field(default_factory=dict)

    # External validation metric used for model selection.
    validation_score: float | None = None

    error: str | None = None

    # Wall-clock duration of this trial, in seconds.
    duration_seconds: float = 0.0


@dataclass
class TuningResult:
    """Results from a hyperparameter search."""

    model_name: str
    task: str
    trials: list[TrialResult]

    best_trial_number: int
    best_config: dict[str, Any]

    selection_metric: str
    best_validation_score: float

    # Total search duration, including preprocessing, in seconds.
    duration_seconds: float = 0.0
