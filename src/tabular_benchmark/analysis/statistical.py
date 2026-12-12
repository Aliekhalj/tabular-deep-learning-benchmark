"""Paired statistical comparisons across benchmark datasets.

Each dataset is one paired experimental unit. Inputs are dataset-level held-out
test scores from validated experiment JSON records; trials and examples are
never treated as independent observations.
"""

from __future__ import annotations

import csv
import itertools
import math
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy import stats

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
DEFAULT_PERMUTATIONS = 100_000
DEFAULT_RANDOM_SEED = 20261212
EXACT_FRIEDMAN_LIMIT = 1_000_000


@dataclass(frozen=True)
class StatisticalAnalysis:
    omnibus_rows: tuple[dict[str, Any], ...]
    pairwise_rows: tuple[dict[str, Any], ...]
    adjusted_rows: tuple[dict[str, Any], ...]


def _holm_adjust(p_values: Iterable[float]) -> list[float]:
    """Holm step-down adjusted p-values, returned in the input order."""
    values = [float(value) for value in p_values]
    if any(not math.isfinite(value) or value < 0 or value > 1 for value in values):
        raise ValueError("p-values must be finite values between 0 and 1")
    order = sorted(range(len(values)), key=values.__getitem__)
    adjusted = [0.0] * len(values)
    running_max = 0.0
    count = len(values)
    for rank, index in enumerate(order):
        running_max = max(running_max, (count - rank) * values[index])
        adjusted[index] = min(1.0, running_max)
    return adjusted


def _exact_wilcoxon(differences: Iterable[float]) -> dict[str, float | int]:
    """Exact two-sided signed-rank sign-flip test with Wilcox zero handling.

    Exact zero differences are omitted before ranking (``zero_method='wilcox'``).
    Tied absolute differences receive average ranks. With at most eleven datasets,
    exhaustive sign enumeration requires no more than 2,048 assignments.
    """
    values = np.asarray(tuple(differences), dtype=float)
    if values.ndim != 1 or not np.all(np.isfinite(values)):
        raise ValueError("differences must be a one-dimensional finite sequence")
    zeros = values == 0
    nonzero = values[~zeros]
    if len(nonzero) == 0:
        return {"n_nonzero": 0, "n_zero": int(np.count_nonzero(zeros)), "w_plus": 0.0, "p_raw": 1.0}

    ranks = stats.rankdata(np.abs(nonzero), method="average")
    observed_w_plus = float(ranks[nonzero > 0].sum())
    center = float(ranks.sum()) / 2.0
    observed_distance = abs(observed_w_plus - center)
    extreme = 0
    assignments = 1 << len(ranks)
    tolerance = 1e-12
    for mask in range(assignments):
        w_plus = sum(
            rank for index, rank in enumerate(ranks) if mask & (1 << index)
        )
        if abs(w_plus - center) + tolerance >= observed_distance:
            extreme += 1
    return {
        "n_nonzero": int(len(nonzero)),
        "n_zero": int(np.count_nonzero(zeros)),
        "w_plus": observed_w_plus,
        "p_raw": extreme / assignments,
    }


def _exact_sign_test(differences: Iterable[float]) -> dict[str, int | float]:
    """Two-sided exact binomial sign test, omitting exact zero differences."""
    values = np.asarray(tuple(differences), dtype=float)
    if values.ndim != 1 or not np.all(np.isfinite(values)):
        raise ValueError("differences must be a one-dimensional finite sequence")
    positive = int(np.count_nonzero(values > 0))
    negative = int(np.count_nonzero(values < 0))
    zeros = int(np.count_nonzero(values == 0))
    n = positive + negative
    p_value = float(stats.binomtest(positive, n, p=0.5, alternative="two-sided").pvalue) if n else 1.0
    return {"n_positive": positive, "n_negative": negative, "n_zero": zeros, "p_raw": p_value}


def _friedman_q(ranks: np.ndarray) -> float:
    """Compute tie-corrected Friedman Q from an n-datasets by k-model rank matrix."""
    n, k = ranks.shape
    if n < 1 or k < 3:
        raise ValueError("Friedman testing requires datasets and at least three models")
    rank_sums = ranks.sum(axis=0)
    base = 12.0 / (n * k * (k + 1)) * float(np.square(rank_sums).sum()) - 3 * n * (k + 1)
    tie_sum = 0
    for row in ranks:
        _, counts = np.unique(row, return_counts=True)
        tie_sum += sum(int(count**3 - count) for count in counts if count > 1)
    correction = 1.0 - tie_sum / (n * (k**3 - k))
    if correction == 0:
        return 0.0
    return max(0.0, base / correction)


def _friedman_permutation_test(
    scores: Iterable[Iterable[float]],
    *,
    n_resamples: int = DEFAULT_PERMUTATIONS,
    seed: int = DEFAULT_RANDOM_SEED,
    exact_limit: int = EXACT_FRIEDMAN_LIMIT,
    batch_size: int = 2_000,
) -> dict[str, float | int | str]:
    """Within-dataset model-label permutation test on tie-adjusted ranks.

    Exhaustively enumerates the joint permutation space when it is small enough;
    otherwise uses a seeded Monte Carlo randomization test with the add-one p-value.
    """
    values = np.asarray(tuple(tuple(row) for row in scores), dtype=float)
    if values.ndim != 2 or values.shape[0] < 1 or values.shape[1] < 3:
        raise ValueError("scores must have shape (datasets, at least three models)")
    if not np.all(np.isfinite(values)):
        raise ValueError("scores must be finite")
    if n_resamples < 1 or batch_size < 1:
        raise ValueError("n_resamples and batch_size must be positive")

    ranks = stats.rankdata(-values, axis=1, method="average")
    observed = _friedman_q(ranks)
    if observed == 0:
        return {
            "statistic": 0.0,
            "p_raw": 1.0,
            "method": "degenerate_all_tied",
            "permutations": 1,
        }

    n, k = ranks.shape
    arrangement_count = math.factorial(k) ** n
    tolerance = 1e-12
    if arrangement_count <= exact_limit:
        permutations = tuple(itertools.permutations(range(k)))
        extreme = 0
        total = 0
        for assignment in itertools.product(permutations, repeat=n):
            shuffled = np.stack([ranks[row][list(perm)] for row, perm in enumerate(assignment)])
            if _friedman_q(shuffled) + tolerance >= observed:
                extreme += 1
            total += 1
        return {
            "statistic": observed,
            "p_raw": extreme / total,
            "method": "exact_within_dataset_permutation",
            "permutations": total,
        }

    rng = np.random.default_rng(seed)
    extreme = 0
    completed = 0
    while completed < n_resamples:
        batch = min(batch_size, n_resamples - completed)
        order = np.argsort(rng.random((batch, n, k)), axis=2)
        repeated_ranks = np.broadcast_to(ranks, (batch, n, k))
        shuffled = np.take_along_axis(repeated_ranks, order, axis=2)
        rank_sums = shuffled.sum(axis=1)
        base = 12.0 / (n * k * (k + 1)) * np.square(rank_sums).sum(axis=1) - 3 * n * (k + 1)
        tie_sum = 0
        for row in ranks:
            _, counts = np.unique(row, return_counts=True)
            tie_sum += sum(int(count**3 - count) for count in counts if count > 1)
        correction = 1.0 - tie_sum / (n * (k**3 - k))
        statistics = np.maximum(0.0, base / correction)
        extreme += int(np.count_nonzero(statistics + tolerance >= observed))
        completed += batch
    return {
        "statistic": observed,
        "p_raw": (extreme + 1) / (n_resamples + 1),
        "method": "monte_carlo_within_dataset_permutation",
        "permutations": n_resamples,
    }


def _scores_from_comparison(comparison: Any) -> np.ndarray:
    return np.asarray(
        [[float(row[model]) for model in comparison.models] for row in comparison.per_dataset],
        dtype=float,
    )


def build_statistical_analysis(
    performance: PerformanceAnalysis,
    *,
    n_resamples: int = DEFAULT_PERMUTATIONS,
    seed: int = DEFAULT_RANDOM_SEED,
) -> StatisticalAnalysis:
    """Run omnibus, paired tests, exact sign sensitivities, and Holm corrections."""
    omnibus: list[dict[str, Any]] = []
    pairwise: list[dict[str, Any]] = []
    pair_aux: dict[str, list[int]] = {}

    for cohort_index, (cohort, scope) in enumerate(COHORTS):
        comparison = performance.comparisons[cohort]
        matrix = _scores_from_comparison(comparison)
        n_datasets, n_models = matrix.shape
        if n_datasets == 0:
            raise ValueError(f"No datasets available in cohort {cohort!r}")
        ranks = stats.rankdata(-matrix, axis=1, method="average")
        friedman_stat = _friedman_q(ranks)
        if friedman_stat == 0:
            asymptotic_p = 1.0
        else:
            asymptotic_p = float(stats.chi2.sf(friedman_stat, n_models - 1))
        permutation = _friedman_permutation_test(
            matrix,
            n_resamples=n_resamples,
            seed=seed + cohort_index,
        )
        row_index = len(omnibus)
        omnibus.append(
            {
                "cohort": cohort,
                "scope": scope,
                "metric": comparison.metric,
                "datasets": n_datasets,
                "models": n_models,
                "friedman_statistic": friedman_stat,
                "degrees_of_freedom": n_models - 1,
                "friedman_p_raw": asymptotic_p,
                "friedman_p_holm_primary": None,
                "permutation_p_raw": permutation["p_raw"],
                "permutation_p_holm_primary": None,
                "permutation_method": permutation["method"],
                "permutations": permutation["permutations"],
                "random_seed": seed + cohort_index,
            }
        )
        pair_indices: list[int] = []
        for left, right in itertools.combinations(range(n_models), 2):
            differences = matrix[:, left] - matrix[:, right]
            wilcoxon = _exact_wilcoxon(differences)
            sign = _exact_sign_test(differences)
            pair_indices.append(len(pairwise))
            pairwise.append(
                {
                    "cohort": cohort,
                    "scope": scope,
                    "metric": comparison.metric,
                    "model_a": comparison.models[left],
                    "model_b": comparison.models[right],
                    "datasets": n_datasets,
                    "model_a_wins": int(sign["n_positive"]),
                    "model_b_wins": int(sign["n_negative"]),
                    "exact_ties": int(wilcoxon["n_zero"]),
                    "wilcoxon_nonzero_pairs": int(wilcoxon["n_nonzero"]),
                    "wilcoxon_w_plus": wilcoxon["w_plus"],
                    "wilcoxon_p_raw": wilcoxon["p_raw"],
                    "wilcoxon_p_holm": None,
                    "sign_test_nonzero_pairs": int(sign["n_positive"] + sign["n_negative"]),
                    "sign_test_p_raw": sign["p_raw"],
                    "sign_test_p_holm": None,
                }
            )
        pair_aux[cohort] = pair_indices

    primary_rows = [idx for idx, (cohort, scope) in enumerate(COHORTS) if scope == "primary"]
    primary_asymptotic = _holm_adjust([float(omnibus[i]["friedman_p_raw"]) for i in primary_rows])
    primary_permutation = _holm_adjust([float(omnibus[i]["permutation_p_raw"]) for i in primary_rows])
    for idx, adjusted_a, adjusted_p in zip(primary_rows, primary_asymptotic, primary_permutation):
        omnibus[idx]["friedman_p_holm_primary"] = adjusted_a
        omnibus[idx]["permutation_p_holm_primary"] = adjusted_p

    for cohort, indices in pair_aux.items():
        wilcoxon_adjusted = _holm_adjust([float(pairwise[i]["wilcoxon_p_raw"]) for i in indices])
        sign_adjusted = _holm_adjust([float(pairwise[i]["sign_test_p_raw"]) for i in indices])
        for idx, wilcoxon_p, sign_p in zip(indices, wilcoxon_adjusted, sign_adjusted):
            pairwise[idx]["wilcoxon_p_holm"] = wilcoxon_p
            pairwise[idx]["sign_test_p_holm"] = sign_p

    adjusted_rows: list[dict[str, Any]] = []
    for row in omnibus:
        for method, raw_field, adj_field, family in (
            ("friedman_chi_square", "friedman_p_raw", "friedman_p_holm_primary", "two_primary_omnibus_tests"),
            ("friedman_permutation", "permutation_p_raw", "permutation_p_holm_primary", "two_primary_omnibus_tests"),
        ):
            adjusted_rows.append(
                {
                    "family": family if row["scope"] == "primary" else "supplementary_single_omnibus",
                    "cohort": row["cohort"],
                    "comparison": "all models",
                    "test": method,
                    "p_raw": row[raw_field],
                    "p_holm": row[adj_field] if row["scope"] == "primary" else "",
                }
            )
    for row in pairwise:
        for method, raw_field, adj_field in (
            ("wilcoxon_signed_rank_exact", "wilcoxon_p_raw", "wilcoxon_p_holm"),
            ("sign_test_exact_sensitivity", "sign_test_p_raw", "sign_test_p_holm"),
        ):
            adjusted_rows.append(
                {
                    "family": f"{row['cohort']}_15_pairwise_tests" if row["scope"] == "primary" else "regression_sensitivity_10_pairwise_tests",
                    "cohort": row["cohort"],
                    "comparison": f"{row['model_a']} vs {row['model_b']}",
                    "test": method,
                    "p_raw": row[raw_field],
                    "p_holm": row[adj_field],
                }
            )
    return StatisticalAnalysis(tuple(omnibus), tuple(pairwise), tuple(adjusted_rows))


def _write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    values = list(rows)
    if not values:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(values[0]))
        writer.writeheader()
        writer.writerows(values)


def write_statistical_outputs(
    analysis: StatisticalAnalysis,
    output_dir: str | Path,
    *,
    n_resamples: int = DEFAULT_PERMUTATIONS,
) -> tuple[Path, ...]:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    tables = (
        ("omnibus_results.csv", analysis.omnibus_rows),
        ("pairwise_results.csv", analysis.pairwise_rows),
        ("multiple_comparison_adjustments.csv", analysis.adjusted_rows),
    )
    paths: list[Path] = []
    for filename, rows in tables:
        path = destination / filename
        _write_csv(path, rows)
        paths.append(path)

    methodology = destination / "methodology.md"
    methodology.write_text(
        """# Statistical analysis

## Data and experimental unit

The paired experimental unit is the dataset. Every score is the held-out `test_score` from a validated completed experiment JSON; accuracy is used for classification and R² for regression, with higher values better. Hyperparameter trials, epochs, and individual examples are not treated as independent observations. This selected benchmark supports conclusions about these datasets and this experimental protocol, not all possible tabular datasets.

The primary cohorts are classification (11 datasets, six models) and primary regression (10 datasets, six models). The regression sensitivity cohort uses 12 datasets and five models, excluding FT-Transformer, and is supplementary. The incomplete ISOLET and superconduct FT-Transformer regression runs have no score and are excluded from comparisons.

## Omnibus comparisons

The Friedman test compares within-dataset model ranks, using descending score order and average ranks for exact score ties. The reported chi-square statistic uses the standard tie correction; its p-value is the usual chi-square approximation with k−1 degrees of freedom. Because there are only 10 or 11 blocks, that asymptotic calibration may be inaccurate and power is limited.

We also report a within-dataset model-label permutation sensitivity test on the tie-adjusted Friedman statistic. It preserves each dataset's rank and tie pattern while permuting model labels within each dataset. Exhaustive enumeration is used only when the full (k!)^n assignment space is at most 1,000,000; otherwise a seeded Monte Carlo sample of """ + f"{n_resamples:,}""" + """ assignments is used, with the add-one p-value `(extreme + 1)/(resamples + 1)`. For the real six-model primary cohorts exhaustive enumeration is infeasible, so these permutation p-values are Monte Carlo estimates. Their randomization interpretation assumes model-label exchangeability within datasets under the null; this is a sensitivity analysis, not a way to remove the selected-dataset limitation. Holm adjustment is applied across the two primary omnibus p-values separately for the chi-square and permutation methods. The sensitivity omnibus results are supplementary and are not included in the primary correction family.

## Pairwise comparisons

Pairwise tests use paired test-score differences, oriented as model A minus model B, and are two-sided. The Wilcoxon signed-rank test omits exact zero differences (Wilcox convention), ranks absolute nonzero differences with average ranks for ties, and exhaustively enumerates all sign assignments. Its exact conditional p-value assumes independent, symmetrically distributed paired differences under the null. We cannot establish symmetry from only 10 or 11 selected, potentially heterogeneous datasets; treat Wilcoxon results cautiously and read them alongside the sign-test sensitivity results. The dataset panel may also contain related datasets, weakening the independence assumption. Results therefore concern the signed-rank null/pseudomedian, not an unrestricted difference in means.

An exact two-sided sign test is included as a sensitivity analysis. It omits exact zero differences and tests whether positive and negative differences are equally likely, without assuming symmetric difference magnitudes. It discards magnitude information and also has low power at these sample sizes.

Holm step-down correction is applied to the 15 pairwise Wilcoxon tests within each primary task. Sign-test sensitivity p-values are Holm-adjusted in their own 15-test families. The supplementary five-model regression cohort has separate Holm families of 10 tests for each pairwise method. Raw and adjusted p-values are both reported. No effect sizes or confidence intervals are computed in this stage.
""",
        encoding="utf-8",
    )
    paths.append(methodology)
    return tuple(paths)


def analyze_results(
    results_dir: str | Path,
    *,
    output_dir: str | Path | None = None,
    n_resamples: int = DEFAULT_PERMUTATIONS,
    seed: int = DEFAULT_RANDOM_SEED,
    models: Iterable[str] = DEFAULT_MODELS,
) -> tuple[StatisticalAnalysis, tuple[Path, ...]]:
    """Load validated JSON records, run comparisons, and write statistical outputs."""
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
    analysis = build_statistical_analysis(
        performance, n_resamples=n_resamples, seed=seed
    )
    destination = Path(output_dir) if output_dir is not None else results_path / "analysis_statistical"
    return analysis, write_statistical_outputs(
        analysis, destination, n_resamples=n_resamples
    )
