"""Paired effect sizes and dataset-level bootstrap uncertainty.

All inputs come from the validated performance cohorts, which contain only
completed experiment JSON ``test_score`` values. Dataset rows are resampled as
paired vectors; trials, epochs, and individual examples are never resampled.
"""

from __future__ import annotations

import csv
import itertools
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy.stats import rankdata

from tabular_benchmark.analysis.coverage import DEFAULT_MODELS, build_coverage_report
from tabular_benchmark.analysis.io import load_experiment_results
from tabular_benchmark.analysis.performance import (
    CLASSIFICATION,
    METRICS,
    REGRESSION,
    PerformanceAnalysis,
    build_performance_analysis,
)


COHORTS = (
    ("classification", "primary"),
    ("regression_primary", "primary"),
    ("regression_sensitivity", "supplementary"),
)
DEFAULT_BOOTSTRAP_REPLICATES = 20_000
DEFAULT_RANDOM_SEED = 20261212


@dataclass(frozen=True)
class EffectSizeAnalysis:
    pairwise_rows: dict[str, tuple[dict[str, Any], ...]]
    rank_rows: dict[str, tuple[dict[str, Any], ...]]
    bootstrap_replicates: int
    random_seed: int


def _paired_rank_biserial(differences: Iterable[float]) -> float:
    """Matched-pairs rank-biserial correlation; positive favors model A.

    Exact zero differences are omitted. Absolute nonzero differences receive
    average ranks, and r_rb = (W+ - W-) / (W+ + W-). If every difference is
    zero, there are no signed ranks and the effect is defined as zero.
    """
    values = np.asarray(tuple(differences), dtype=float)
    if values.ndim != 1 or not np.all(np.isfinite(values)):
        raise ValueError("differences must be a one-dimensional finite sequence")
    nonzero = values[values != 0]
    if len(nonzero) == 0:
        return 0.0
    ranks = rankdata(np.abs(nonzero), method="average")
    w_plus = float(ranks[nonzero > 0].sum())
    w_minus = float(ranks[nonzero < 0].sum())
    denominator = w_plus + w_minus
    return (w_plus - w_minus) / denominator if denominator else 0.0


def _bootstrap_indices(
    n_datasets: int,
    n_replicates: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw paired dataset indices, preserving the complete score vector."""
    if n_datasets < 1:
        raise ValueError("at least one dataset is required")
    if n_replicates < 1:
        raise ValueError("n_replicates must be positive")
    return rng.integers(0, n_datasets, size=(n_replicates, n_datasets))


def _bootstrap_score_vectors(
    score_matrix: np.ndarray,
    indices: np.ndarray,
) -> np.ndarray:
    """Apply one shared dataset-index sample to every model score column."""
    if score_matrix.ndim != 2 or score_matrix.shape[0] < 1:
        raise ValueError("score_matrix must have shape (datasets, models)")
    if indices.ndim != 2 or indices.shape[1] != score_matrix.shape[0]:
        raise ValueError("each bootstrap replicate must draw n_datasets indices")
    return score_matrix[indices]


def _percentile_interval(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    bounds = np.quantile(values, (0.025, 0.975), axis=0, method="linear")
    return bounds[0], bounds[1]


def _comparison_scores(comparison: Any) -> np.ndarray:
    matrix = np.asarray(
        [
            [float(row[model]) for model in comparison.models]
            for row in comparison.per_dataset
        ],
        dtype=float,
    )
    if matrix.ndim != 2 or matrix.shape != (len(comparison.datasets), len(comparison.models)):
        raise ValueError(f"Invalid score table for cohort {comparison.name!r}")
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"Non-finite score in cohort {comparison.name!r}")
    return matrix


def build_effect_size_analysis(
    performance: PerformanceAnalysis,
    *,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_REPLICATES,
    seed: int = DEFAULT_RANDOM_SEED,
) -> EffectSizeAnalysis:
    """Calculate paired differences and rank uncertainty for all A2 cohorts."""
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive")

    pairwise: dict[str, tuple[dict[str, Any], ...]] = {}
    rank_results: dict[str, tuple[dict[str, Any], ...]] = {}
    for cohort_index, (cohort, scope) in enumerate(COHORTS):
        comparison = performance.comparisons[cohort]
        scores = _comparison_scores(comparison)
        n_datasets, n_models = scores.shape
        rng = np.random.default_rng(seed + cohort_index)
        indices = _bootstrap_indices(n_datasets, n_bootstrap, rng)
        sampled_scores = _bootstrap_score_vectors(scores, indices)

        pair_rows: list[dict[str, Any]] = []
        for model_a_idx, model_b_idx in itertools.combinations(range(n_models), 2):
            observed_differences = scores[:, model_a_idx] - scores[:, model_b_idx]
            replicate_differences = (
                sampled_scores[:, :, model_a_idx] - sampled_scores[:, :, model_b_idx]
            )
            mean_ci_low, mean_ci_high = _percentile_interval(
                replicate_differences.mean(axis=1)
            )
            median_ci_low, median_ci_high = _percentile_interval(
                np.median(replicate_differences, axis=1)
            )
            pair_rows.append(
                {
                    "cohort": cohort,
                    "scope": scope,
                    "task": comparison.task,
                    "metric": comparison.metric,
                    "difference_units": (
                        "accuracy proportion" if comparison.task == CLASSIFICATION else "R2 units"
                    ),
                    "model_a": comparison.models[model_a_idx],
                    "model_b": comparison.models[model_b_idx],
                    "datasets": n_datasets,
                    "model_a_wins": int(np.count_nonzero(observed_differences > 0)),
                    "model_b_wins": int(np.count_nonzero(observed_differences < 0)),
                    "exact_ties": int(np.count_nonzero(observed_differences == 0)),
                    "mean_paired_difference_a_minus_b": float(observed_differences.mean()),
                    "mean_difference_ci95_lower": float(mean_ci_low),
                    "mean_difference_ci95_upper": float(mean_ci_high),
                    "median_paired_difference_a_minus_b": float(np.median(observed_differences)),
                    "median_difference_ci95_lower": float(median_ci_low),
                    "median_difference_ci95_upper": float(median_ci_high),
                    "matched_pairs_rank_biserial_a_minus_b": _paired_rank_biserial(
                        observed_differences
                    ),
                    "rank_biserial_nonzero_pairs": int(
                        np.count_nonzero(observed_differences != 0)
                    ),
                    "bootstrap_replicates": n_bootstrap,
                    "random_seed": seed + cohort_index,
                }
            )
        pairwise[cohort] = tuple(pair_rows)

        # Ranks are recalculated inside every resample, preserving score ties.
        sampled_ranks = rankdata(-sampled_scores, axis=2, method="average")
        bootstrap_mean_ranks = sampled_ranks.mean(axis=1)
        rank_low, rank_high = _percentile_interval(bootstrap_mean_ranks)
        observed_ranks = rankdata(-scores, axis=1, method="average")
        observed_mean_ranks = observed_ranks.mean(axis=0)
        bootstrap_sd = bootstrap_mean_ranks.std(axis=0, ddof=0)
        rank_rows = tuple(
            {
                "cohort": cohort,
                "scope": scope,
                "task": comparison.task,
                "metric": comparison.metric,
                "model": model,
                "datasets": n_datasets,
                "observed_mean_rank": float(observed_mean_ranks[index]),
                "mean_rank_ci95_lower": float(rank_low[index]),
                "mean_rank_ci95_upper": float(rank_high[index]),
                "bootstrap_mean_rank_std_ddof0": float(bootstrap_sd[index]),
                "bootstrap_replicates": n_bootstrap,
                "random_seed": seed + cohort_index,
            }
            for index, model in enumerate(comparison.models)
        )
        rank_results[cohort] = rank_rows

    return EffectSizeAnalysis(pairwise, rank_results, n_bootstrap, seed)


def _write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    values = list(rows)
    if not values:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(values[0]))
        writer.writeheader()
        writer.writerows(values)


def write_effect_size_outputs(
    analysis: EffectSizeAnalysis,
    output_dir: str | Path,
) -> tuple[Path, ...]:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    filenames = {
        "classification": (
            "classification_pairwise_effect_sizes.csv",
            "classification_rank_uncertainty.csv",
        ),
        "regression_primary": (
            "regression_primary_pairwise_effect_sizes.csv",
            "regression_primary_rank_uncertainty.csv",
        ),
        "regression_sensitivity": (
            "regression_sensitivity_pairwise_effect_sizes.csv",
            "regression_sensitivity_rank_uncertainty.csv",
        ),
    }
    paths: list[Path] = []
    for cohort, (pair_filename, rank_filename) in filenames.items():
        pair_path = destination / pair_filename
        rank_path = destination / rank_filename
        _write_csv(pair_path, analysis.pairwise_rows[cohort])
        _write_csv(rank_path, analysis.rank_rows[cohort])
        paths.extend((pair_path, rank_path))

    methodology = destination / "methodology.md"
    methodology.write_text(
        f"""# Paired effect sizes and uncertainty

## Source data and cohorts

Scores come only from validated completed experiment JSON records and use held-out `test_score`: accuracy for classification and R² for regression. The dataset is the paired sampling unit. Hyperparameter trials, epochs, and individual examples are never resampled. The same complete model-score vector is retained whenever a dataset is drawn. No score is assigned to failed, interrupted, or incomplete experiments.

The primary classification cohort has 11 datasets and six models. Primary regression has 10 datasets and six models. Supplementary regression sensitivity has 12 datasets and five models, excluding FT-Transformer. ISOLET and superconduct FT-Transformer results remain missing and are excluded; no scores are imputed.

## Paired differences and effect size

Each pair uses `model_a_test_score − model_b_test_score`; positive values favor model A. Mean and median paired differences are reported in score units. Their 95% percentile bootstrap intervals use {analysis.bootstrap_replicates:,} resamples by default, with random seed {analysis.random_seed}. Each replicate draws n datasets with replacement and applies the same sampled indices to every model. The mean or median is recalculated from the paired differences in each replicate; interval limits are the empirical 2.5th and 97.5th percentiles using linear quantiles.

The matched-pairs rank-biserial correlation is defined as `r_rb = (W+ − W−)/(W+ + W−)`, where W+ and W− are the sums of average ranks of positive and negative paired differences after ranking their absolute nonzero magnitudes. Exact zero differences are omitted, matching A3's Wilcox convention; ties among absolute nonzero differences receive average ranks. This definition yields values from −1 to +1, with positive values favoring model A. If all paired differences are zero, r_rb is defined as 0 because there are no signed ranks. This is a paired signed-rank effect size; no independent-sample effect size is used.

## Rank uncertainty

Within each dataset, models are ranked by descending score and exact score ties receive average ranks, consistent with A2. Each bootstrap replicate resamples whole datasets using the same index sample for all models, recalculates ranks within every sampled dataset, and averages each model's ranks. The tables report the observed mean rank, the 95% percentile bootstrap interval, and the population standard deviation (ddof=0) of bootstrap mean ranks.

## Limitations

These intervals describe dataset-resampling uncertainty for this selected benchmark collection and protocol, not uncertainty across all possible tabular datasets. With only 10 or 11 primary datasets, bootstrap distributions and percentile intervals can be unstable and should not be read as highly precise. The 12-dataset sensitivity interval is supplementary. Overlapping rank intervals are not a formal significance test, and interval overlap or non-overlap is not used to establish significance. The paired score intervals and rank intervals complement the A3 tests; they do not replace them.
""",
        encoding="utf-8",
    )
    paths.append(methodology)
    return tuple(paths)


def analyze_results(
    results_dir: str | Path,
    *,
    output_dir: str | Path | None = None,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_REPLICATES,
    seed: int = DEFAULT_RANDOM_SEED,
    models: Iterable[str] = DEFAULT_MODELS,
) -> tuple[EffectSizeAnalysis, tuple[Path, ...]]:
    """Load validated records, reuse A2 cohorts, and write A4 outputs."""
    results_path = Path(results_dir)
    loaded = load_experiment_results(results_path)
    config_path = results_path.parent / "configs" / "datasets.toml"
    with config_path.open("rb") as file:
        config = tomllib.load(file)
    tasks = {
        name: spec["task"]
        for name, spec in config.get("datasets", {}).items()
        if isinstance(spec, dict) and spec.get("task") in METRICS
    }
    datasets_by_task = {
        task: tuple(name for name, value in tasks.items() if value == task)
        for task in (CLASSIFICATION, REGRESSION)
    }
    coverage = build_coverage_report(
        results_path, datasets=tuple(tasks), models=models, load_report=loaded
    )
    performance = build_performance_analysis(
        loaded,
        datasets_by_task=datasets_by_task,
        models=models,
        coverage_report=coverage,
    )
    analysis = build_effect_size_analysis(
        performance, n_bootstrap=n_bootstrap, seed=seed
    )
    destination = Path(output_dir) if output_dir is not None else results_path / "analysis_effect_sizes"
    return analysis, write_effect_size_outputs(analysis, destination)
