import warnings
from typing import Any

from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.exceptions import ConvergenceWarning
from xgboost import XGBClassifier, XGBRegressor


MASTER_SEED = 42
BENCHMARK_N_ESTIMATORS = 300


warnings.filterwarnings("ignore", category=ConvergenceWarning)


def build_baseline_models(
    task: str,
    seed: int = MASTER_SEED,
    n_estimators: int = BENCHMARK_N_ESTIMATORS,
    n_jobs: int = -1,
    device: str = "cpu",
) -> dict[str, Any]:
    """Build the three tree-based baseline estimators for a classification or regression task.

    The estimator configurations follow the original tabular benchmark
    repository. Hyperparameters selected during tuning can be applied later
    using sklearn's set_params interface.
    """
    if task not in {"classification", "regression"}:
        raise ValueError(
            "task must be either 'classification' or 'regression'."
        )

    if not isinstance(seed, int):
        raise TypeError("seed must be an integer.")

    if not isinstance(n_estimators, int):
        raise TypeError("n_estimators must be an integer.")

    if n_estimators < 1:
        raise ValueError("n_estimators must be positive.")

    if not isinstance(n_jobs, int):
        raise TypeError("n_jobs must be an integer.")

    if device not in {"cpu", "cuda"}:
        raise ValueError("device must be either 'cpu' or 'cuda'.")


    if task == "classification":
        return {
            "RandomForest": RandomForestClassifier(
                n_estimators=n_estimators,
                random_state=seed,
                n_jobs=n_jobs,
            ),
            "GBT": GradientBoostingClassifier(
                n_estimators=n_estimators,
                random_state=seed,
            ),
            "XGBoost": XGBClassifier(
                n_estimators=n_estimators,
                random_state=seed,
                eval_metric="logloss",
                verbosity=0,
                n_jobs=n_jobs,
                tree_method = "hist",
                device=device,
            ),
        }

    return {
        "RandomForest": RandomForestRegressor(
            n_estimators=n_estimators,
            random_state=seed,
            n_jobs=n_jobs,
        ),
        "GBT": GradientBoostingRegressor(
            n_estimators=n_estimators,
            random_state=seed,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=n_estimators,
            random_state=seed,
            verbosity=0,
            n_jobs=n_jobs,
            tree_method = "hist",
            device=device,
        ),
    }
