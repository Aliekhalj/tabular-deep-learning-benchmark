"""Reproducible figures from the existing A2 and A4 analysis CSVs."""

from __future__ import annotations

import csv
import itertools
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize


MODEL_ORDER = (
    "RandomForest",
    "GBT",
    "XGBoost",
    "MLP",
    "FT-Transformer",
    "TabNet",
)
COHORT_SPECS = {
    "classification": {
        "scope": "primary",
        "task": "classification",
        "metric": "accuracy",
        "models": MODEL_ORDER,
        "datasets": 11,
        "performance": "classification_per_dataset.csv",
        "ranks": "classification_rank_uncertainty.csv",
        "effects": "classification_pairwise_effect_sizes.csv",
        "title": "Classification",
    },
    "regression_primary": {
        "scope": "primary",
        "task": "regression",
        "metric": "r2",
        "models": MODEL_ORDER,
        "datasets": 10,
        "performance": "regression_primary_per_dataset.csv",
        "ranks": "regression_primary_rank_uncertainty.csv",
        "effects": "regression_primary_pairwise_effect_sizes.csv",
        "title": "Primary regression",
    },
    "regression_sensitivity": {
        "scope": "supplementary",
        "task": "regression",
        "metric": "r2",
        "models": tuple(model for model in MODEL_ORDER if model != "FT-Transformer"),
        "datasets": 12,
        "performance": "regression_sensitivity_per_dataset.csv",
        "ranks": "regression_sensitivity_rank_uncertainty.csv",
        "effects": "regression_sensitivity_pairwise_effect_sizes.csv",
        "title": "Supplementary regression sensitivity",
    },
}
REGRESSION_COLOR_MIN = -0.10
REGRESSION_COLOR_MAX = 1.0


@dataclass(frozen=True)
class CohortVisualizationData:
    cohort: str
    scope: str
    task: str
    metric: str
    title: str
    models: tuple[str, ...]
    datasets: tuple[str, ...]
    scores: tuple[dict[str, float | str], ...]
    rank_rows: tuple[dict[str, Any], ...]
    effect_rows: tuple[dict[str, Any], ...]


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required analysis CSV not found: {path}")
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def _finite_float(value: str, *, path: Path, column: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{path}: {column} must be numeric, got {value!r}") from error
    if not np.isfinite(number):
        raise ValueError(f"{path}: {column} must be finite, got {value!r}")
    return number


def _load_cohort(
    cohort: str,
    *,
    descriptive_dir: Path,
    effect_dir: Path,
) -> CohortVisualizationData:
    spec = COHORT_SPECS[cohort]
    models = spec["models"]
    performance_path = descriptive_dir / spec["performance"]
    rank_path = effect_dir / spec["ranks"]
    effect_path = effect_dir / spec["effects"]

    performance_rows = _read_csv(performance_path)
    if not performance_rows:
        raise ValueError(f"{performance_path} contains no dataset rows")
    expected_score_columns = {"dataset", *models}
    if set(performance_rows[0]) != expected_score_columns:
        raise ValueError(
            f"{performance_path} columns do not match cohort models: "
            f"{list(performance_rows[0])!r}"
        )
    datasets = tuple(row["dataset"] for row in performance_rows)
    if len(datasets) != spec["datasets"] or len(set(datasets)) != len(datasets):
        raise ValueError(
            f"{cohort} expected {spec['datasets']} unique datasets; found {len(datasets)}"
        )
    if spec["task"] == "regression" and "Ailerons" not in datasets:
        raise ValueError(f"{cohort} must retain the Ailerons dataset")
    scores: list[dict[str, float | str]] = []
    for row in performance_rows:
        scores.append(
            {
                "dataset": row["dataset"],
                **{
                    model: _finite_float(row[model], path=performance_path, column=model)
                    for model in models
                },
            }
        )

    rank_rows_raw = _read_csv(rank_path)
    rank_expected = {"cohort", "scope", "task", "metric", "model", "datasets", "observed_mean_rank", "mean_rank_ci95_lower", "mean_rank_ci95_upper", "bootstrap_mean_rank_std_ddof0", "bootstrap_replicates", "random_seed"}
    if not rank_rows_raw or set(rank_rows_raw[0]) != rank_expected:
        raise ValueError(f"Unexpected rank-uncertainty schema in {rank_path}")
    rank_rows_by_model: dict[str, dict[str, Any]] = {}
    for row in rank_rows_raw:
        if (
            row["cohort"] != cohort
            or row["scope"] != spec["scope"]
            or row["task"] != spec["task"]
            or row["metric"] != spec["metric"]
            or int(row["datasets"]) != spec["datasets"]
        ):
            raise ValueError(f"Cohort metadata mismatch in {rank_path}: {row!r}")
        if row["model"] in rank_rows_by_model:
            raise ValueError(f"Duplicate model row in {rank_path}: {row['model']}")
        rank_rows_by_model[row["model"]] = {
            **row,
            **{
                name: _finite_float(row[name], path=rank_path, column=name)
                for name in (
                    "observed_mean_rank",
                    "mean_rank_ci95_lower",
                    "mean_rank_ci95_upper",
                    "bootstrap_mean_rank_std_ddof0",
                )
            },
        }
    if tuple(rank_rows_by_model) != models:
        raise ValueError(f"Model coverage/order mismatch in {rank_path}")

    effect_rows_raw = _read_csv(effect_path)
    effect_expected = {
        "cohort", "scope", "task", "metric", "difference_units", "model_a", "model_b", "datasets",
        "model_a_wins", "model_b_wins", "exact_ties", "mean_paired_difference_a_minus_b",
        "mean_difference_ci95_lower", "mean_difference_ci95_upper",
        "median_paired_difference_a_minus_b", "median_difference_ci95_lower",
        "median_difference_ci95_upper", "matched_pairs_rank_biserial_a_minus_b",
        "rank_biserial_nonzero_pairs", "bootstrap_replicates", "random_seed",
    }
    if not effect_rows_raw or set(effect_rows_raw[0]) != effect_expected:
        raise ValueError(f"Unexpected pairwise-effect schema in {effect_path}")
    effect_rows: list[dict[str, Any]] = []
    for row in effect_rows_raw:
        if (
            row["cohort"] != cohort
            or row["scope"] != spec["scope"]
            or row["task"] != spec["task"]
            or row["metric"] != spec["metric"]
            or int(row["datasets"]) != spec["datasets"]
        ):
            raise ValueError(f"Cohort metadata mismatch in {effect_path}: {row!r}")
        expected_units = "accuracy proportion" if spec["task"] == "classification" else "R2 units"
        if row["difference_units"] != expected_units:
            raise ValueError(f"Unexpected effect-size units in {effect_path}: {row['difference_units']!r}")
        effect_rows.append(
            {
                **row,
                **{
                    name: _finite_float(row[name], path=effect_path, column=name)
                    for name in (
                        "median_paired_difference_a_minus_b",
                        "median_difference_ci95_lower",
                        "median_difference_ci95_upper",
                        "matched_pairs_rank_biserial_a_minus_b",
                    )
                },
            }
        )
    expected_pairs = tuple(itertools.combinations(models, 2))
    observed_pairs = tuple((row["model_a"], row["model_b"]) for row in effect_rows)
    if observed_pairs != expected_pairs:
        raise ValueError(f"Pair coverage/order mismatch in {effect_path}")

    return CohortVisualizationData(
        cohort=cohort,
        scope=spec["scope"],
        task=spec["task"],
        metric=spec["metric"],
        title=spec["title"],
        models=models,
        datasets=datasets,
        scores=tuple(scores),
        rank_rows=tuple(rank_rows_by_model[model] for model in models),
        effect_rows=tuple(effect_rows),
    )


def load_visualization_data(
    results_dir: str | Path = "results",
) -> dict[str, CohortVisualizationData]:
    """Load and validate the existing A2 and A4 CSVs without recalculating them."""
    root = Path(results_dir)
    descriptive_dir = root / "analysis_descriptive"
    effect_dir = root / "analysis_effect_sizes"
    return {
        cohort: _load_cohort(
            cohort,
            descriptive_dir=descriptive_dir,
            effect_dir=effect_dir,
        )
        for cohort in COHORT_SPECS
    }


def _output_stem(cohort: str, figure_type: str) -> str:
    return f"{cohort}_{figure_type}"


def _save_figure(fig: plt.Figure, output_dir: Path, stem: str) -> tuple[Path, Path]:
    png = output_dir / f"{stem}.png"
    pdf = output_dir / f"{stem}.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(
        pdf,
        bbox_inches="tight",
        facecolor="white",
        metadata={"Creator": "tabular-deep-learning-benchmark analysis.visualization", "CreationDate": None, "ModDate": None},
    )
    plt.close(fig)
    return png, pdf


def plot_rank_uncertainty(data: CohortVisualizationData, output_dir: str | Path) -> tuple[Path, Path]:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    means = np.asarray([row["observed_mean_rank"] for row in data.rank_rows])
    lower = np.asarray([row["mean_rank_ci95_lower"] for row in data.rank_rows])
    upper = np.asarray([row["mean_rank_ci95_upper"] for row in data.rank_rows])
    y = np.arange(len(data.models))
    fig, ax = plt.subplots(figsize=(8.8, max(4.3, 0.62 * len(data.models) + 1.8)))
    ax.hlines(y, lower, upper, color="#505050", linewidth=1.4)
    ax.vlines(lower, y - 0.08, y + 0.08, color="#505050", linewidth=1.0)
    ax.vlines(upper, y - 0.08, y + 0.08, color="#505050", linewidth=1.0)
    ax.plot(means, y, "o", color="#2369a1", markersize=6)
    ax.set_yticks(y, data.models)
    ax.invert_yaxis()
    ax.set_xlim(0.7, len(data.models) + 0.3)
    ax.set_xlabel("Mean rank (lower is better)")
    ax.set_title(f"{data.title}: average model rank with 95% bootstrap interval")
    ax.grid(axis="x", color="#d9d9d9", linewidth=0.7)
    ax.set_axisbelow(True)
    fig.text(
        0.5,
        0.015,
        f"Dataset bootstrap; n={len(data.datasets)}. Interval overlap is not a significance test.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    return _save_figure(fig, destination, _output_stem(data.cohort, "average_rank_uncertainty"))


def plot_performance_heatmap(data: CohortVisualizationData, output_dir: str | Path) -> tuple[Path, Path]:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    matrix = np.asarray([[row[model] for model in data.models] for row in data.scores], dtype=float)
    if data.task == "classification":
        vmin, vmax = 0.0, 1.0
        scale_note = "Color scale: accuracy 0–1; cell values are held-out test scores."
    else:
        vmin, vmax = REGRESSION_COLOR_MIN, REGRESSION_COLOR_MAX
        clipped = np.count_nonzero(matrix < vmin)
        scale_note = (
            f"R² color scale clipped below {vmin:.2f} for {clipped} cell(s); "
            "cell labels show the actual, unclipped test score."
        )
    norm = Normalize(vmin=vmin, vmax=vmax, clip=True)
    fig, ax = plt.subplots(
        figsize=(max(9.0, 1.32 * len(data.models) + 3.0), max(5.5, 0.48 * len(data.datasets) + 2.2))
    )
    image = ax.imshow(matrix, aspect="auto", cmap="cividis", norm=norm)
    ax.set_xticks(np.arange(len(data.models)), data.models, rotation=20, ha="right")
    ax.set_yticks(np.arange(len(data.datasets)), data.datasets)
    metric_label = "Accuracy" if data.metric == "accuracy" else "Test R²"
    ax.set_title(f"{data.title}: dataset-level {metric_label}")
    ax.set_xlabel("Model")
    ax.set_ylabel("Dataset")
    colorbar = fig.colorbar(image, ax=ax, pad=0.02)
    colorbar.set_label(metric_label)
    for row_idx in range(matrix.shape[0]):
        for col_idx in range(matrix.shape[1]):
            value = matrix[row_idx, col_idx]
            color = "white" if norm(value) < 0.48 else "black"
            ax.text(
                col_idx,
                row_idx,
                f"{value:.3f}",
                ha="center",
                va="center",
                fontsize=7.5,
                color=color,
            )
    if data.task == "regression":
        ailerons_index = data.datasets.index("Ailerons")
        ailerons_tabnet = matrix[ailerons_index, data.models.index("TabNet")]
        fig.text(
            0.5,
            0.012,
            scale_note + f" Ailerons / TabNet actual R² = {ailerons_tabnet:.6f}; Ailerons is retained.",
            ha="center",
            fontsize=7.5,
        )
        bottom = 0.07
    else:
        fig.text(0.5, 0.012, scale_note, ha="center", fontsize=8)
        bottom = 0.06
    fig.tight_layout(rect=(0, bottom, 1, 1))
    return _save_figure(fig, destination, _output_stem(data.cohort, "performance_heatmap"))


def plot_pairwise_effects(data: CohortVisualizationData, output_dir: str | Path) -> tuple[Path, Path]:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    rows = data.effect_rows
    medians = np.asarray([row["median_paired_difference_a_minus_b"] for row in rows])
    lower = np.asarray([row["median_difference_ci95_lower"] for row in rows])
    upper = np.asarray([row["median_difference_ci95_upper"] for row in rows])
    y = np.arange(len(rows))
    labels = [f"{row['model_a']} − {row['model_b']}" for row in rows]
    height = max(6.6, 0.37 * len(rows) + 2.8)
    fig, ax = plt.subplots(figsize=(11.4, height))
    ax.axvline(0, color="#555555", linewidth=1.0, linestyle="--", zorder=0)
    ax.hlines(y, lower, upper, color="#555555", linewidth=1.15)
    ax.vlines(lower, y - 0.11, y + 0.11, color="#555555", linewidth=0.9)
    ax.vlines(upper, y - 0.11, y + 0.11, color="#555555", linewidth=0.9)
    ax.plot(medians, y, "o", color="#2369a1", markersize=4.5)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Median paired difference in held-out score (model A − model B)")
    ax.set_title(
        f"{data.title}: median paired effects",
        loc="left",
        fontsize=11,
    )
    ax.grid(axis="x", color="#e0e0e0", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.text(1.025, 1.015, "r_rb", transform=ax.transAxes, ha="left", va="bottom", fontsize=8, fontweight="bold")
    for row_idx, row in enumerate(rows):
        ax.text(
            1.025,
            row_idx,
            f"{row['matched_pairs_rank_biserial_a_minus_b']:+.2f}",
            transform=ax.get_yaxis_transform(),
            ha="left",
            va="center",
            fontsize=8,
        )
    note = "Positive values favor model A. Intervals describe bootstrap uncertainty, not hypothesis tests."
    if data.cohort == "regression_primary":
        note += " Ailerons strongly influences mean differences against TabNet; it is retained as a valid completed experiment."
    fig.text(0.5, 0.012, note, ha="center", fontsize=7.5, wrap=True)
    fig.subplots_adjust(left=0.34, right=0.84, bottom=0.075, top=0.94)
    return _save_figure(fig, destination, _output_stem(data.cohort, "pairwise_median_effects"))


def write_visualization_methodology(
    data: dict[str, CohortVisualizationData],
    output_dir: str | Path,
) -> Path:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    methodology = destination / "methodology.md"
    methodology.write_text(
        """# Benchmark visualizations

## Source tables and cohorts

Figures read the existing A2 dataset-by-model score CSVs under `results/analysis_descriptive/` and A4 rank-uncertainty and paired-effect CSVs under `results/analysis_effect_sizes/`. This visualization pipeline does not load experiment artifacts, recompute scores, or recalculate any A1–A4 statistic.

| Cohort | Datasets | Models | Metric | A2 score source | A4 uncertainty/effect sources |
|---|---:|---:|---|---|---|
| Classification | 11 | 6 | Accuracy (proportion; higher is better) | `classification_per_dataset.csv` | `classification_rank_uncertainty.csv`; `classification_pairwise_effect_sizes.csv` |
| Primary regression | 10 | 6 | R² (higher is better) | `regression_primary_per_dataset.csv` | `regression_primary_rank_uncertainty.csv`; `regression_primary_pairwise_effect_sizes.csv` |
| Supplementary regression sensitivity | 12 | 5 (FT-Transformer excluded) | R² (higher is better) | `regression_sensitivity_per_dataset.csv` | `regression_sensitivity_rank_uncertainty.csv`; `regression_sensitivity_pairwise_effect_sizes.csv` |

Model order follows A2: RandomForest, GBT, XGBoost, MLP, FT-Transformer, TabNet. The sensitivity cohort uses the same order with FT-Transformer omitted.

## Figure interpretation

Average-rank plots show A4 observed mean rank and its 95% dataset-bootstrap interval; lower rank is better. Interval overlap is not a significance test. Dataset-level heatmaps show the A2 held-out test scores numerically. Classification uses a 0–1 accuracy scale. Regression uses a common color range from −0.10 to 1.00; color values below −0.10 are clipped to the lower color boundary. Cell labels remain the actual unmodified scores. Thus the Ailerons TabNet value is visible numerically even though its color is clipped.

Pairwise effect plots use the A4 median paired difference and 95% bootstrap interval, preserving `model A − model B`; positive values favor model A. Matched-pairs rank-biserial correlation is shown beside each comparison. Intervals describe bootstrap uncertainty and are not hypothesis tests.

## Ailerons and limitations

Ailerons is retained in both regression cohorts because it is a valid completed experiment. Its extreme negative TabNet test R² strongly influences primary regression mean differences; the primary regression pairwise plot calls out this sensitivity. The heatmap keeps its actual score label and discloses the color clipping. No dataset or score is omitted or imputed by these figures.

These figures summarize the selected benchmark datasets and existing analysis outputs. Bootstrap intervals based on 10–12 datasets may be unstable and should not be read as precise population intervals. The figures do not establish generalization to all tabular datasets, and visual interval overlap is not a substitute for the A3 tests.
""",
        encoding="utf-8",
    )
    return methodology


def generate_visualizations(
    results_dir: str | Path = "results",
    *,
    output_dir: str | Path | None = None,
) -> tuple[dict[str, CohortVisualizationData], tuple[Path, ...]]:
    """Generate all nine figure families in PNG and vector PDF formats."""
    root = Path(results_dir)
    destination = Path(output_dir) if output_dir is not None else root / "analysis_visualizations"
    data = load_visualization_data(root)
    paths: list[Path] = []
    for cohort in COHORT_SPECS:
        cohort_data = data[cohort]
        paths.extend(plot_rank_uncertainty(cohort_data, destination))
        paths.extend(plot_performance_heatmap(cohort_data, destination))
        paths.extend(plot_pairwise_effects(cohort_data, destination))
    paths.append(write_visualization_methodology(data, destination))
    return data, tuple(paths)
