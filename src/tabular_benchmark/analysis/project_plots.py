"""Generate the combined Phase 2 and Phase 3 report plot set from CSV tables."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from tabular_benchmark.analysis.visualization import (
    COHORT_SPECS,
    load_visualization_data,
    plot_pairwise_effects,
    plot_performance_heatmap,
    plot_rank_uncertainty,
)


PHASE3_MODELS = ("RandomForest", "GBT", "XGBoost", "MLP", "TabNet")


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required analysis table not found: {path}")
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _save_pair(fig: plt.Figure, destination: Path, stem: str) -> tuple[Path, Path]:
    destination.mkdir(parents=True, exist_ok=True)
    png = destination / f"{stem}.png"
    pdf = destination / f"{stem}.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(
        pdf,
        bbox_inches="tight",
        facecolor="white",
        metadata={"Creator": "tabular-deep-learning-benchmark analysis.project_plots", "CreationDate": None, "ModDate": None},
    )
    plt.close(fig)
    return png, pdf


def _rename_phase2_pair(paths: tuple[Path, Path]) -> tuple[Path, Path]:
    output = []
    for path in paths:
        stem = path.stem
        stem = stem.replace("_average_rank_uncertainty", "_mean_rank")
        stem = stem.replace("_pairwise_median_effects", "_pairwise_effects")
        target = path.with_name(f"phase2_{stem}{path.suffix}")
        path.replace(target)
        output.append(target)
    return tuple(output)  # type: ignore[return-value]


def _plot_omnibus(results_dir: Path, output_dir: Path) -> tuple[Path, Path]:
    rows = _read_csv(results_dir / "analysis_statistical" / "omnibus_results.csv")
    primary = [row for row in rows if row["scope"] == "primary"]
    labels = []
    values = []
    for row in primary:
        labels.extend((f"{row['cohort']} · Friedman", f"{row['cohort']} · permutation"))
        values.extend((float(row["friedman_p_holm_primary"]), float(row["permutation_p_holm_primary"])))
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.barh(y, values, color=["#356b9a", "#75a7c8"] * len(primary))
    ax.axvline(0.05, color="#a33a3a", linestyle="--", linewidth=1, label="0.05 reference")
    ax.set_xscale("log")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Holm-adjusted omnibus p-value (log scale)")
    ax.set_title("Phase 2 primary-cohort omnibus tests", loc="left")
    ax.grid(axis="x", color="#e3e3e3", linewidth=0.7)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    return _save_pair(fig, output_dir, "phase2_primary_omnibus_tests")


def _plot_noise(results_dir: Path, output_dir: Path, task: str) -> tuple[Path, Path]:
    rows = [
        row
        for row in _read_csv(results_dir / "analysis_phase3" / "noise_per_dataset.csv")
        if row["metric"] == task and int(row["noise_features"]) > 0
    ]
    levels = sorted({int(row["noise_features"]) for row in rows})
    metric_label = "accuracy" if task == "accuracy" else "R²"
    fig, ax = plt.subplots(figsize=(8.7, 5.2))
    palette = plt.get_cmap("tab10")
    for index, model in enumerate(PHASE3_MODELS):
        medians, lower, upper = [], [], []
        for level in levels:
            values = np.asarray(
                [float(row["mean_paired_difference"]) for row in rows if row["model"] == model and int(row["noise_features"]) == level],
                dtype=float,
            )
            medians.append(float(np.median(values)))
            lower.append(float(np.quantile(values, 0.25)))
            upper.append(float(np.quantile(values, 0.75)))
        color = palette(index)
        ax.plot(levels, medians, marker="o", label=model, color=color)
        ax.fill_between(levels, lower, upper, color=color, alpha=0.12)
    ax.axhline(0, color="#555555", linestyle="--", linewidth=0.9)
    ax.set_xlabel("Number of injected standard-normal features")
    ax.set_ylabel(f"Median per-dataset paired change in {metric_label} (score units)")
    ax.set_title(f"Phase 3 noise-feature response · {task}", loc="left")
    ax.grid(color="#e4e4e4", linewidth=0.7)
    ax.legend(frameon=False, ncol=2)
    ax.text(0.01, -0.19, "Line: median across datasets; band: interquartile range (descriptive, not a confidence interval).", transform=ax.transAxes, fontsize=8)
    fig.tight_layout()
    return _save_pair(fig, output_dir, f"phase3_noise_{task}")


def _plot_dataset_change(
    results_dir: Path,
    output_dir: Path,
    *,
    filename: str,
    metric: str,
    value_column: str,
    title: str,
    stem: str,
    ylabel: str,
) -> tuple[Path, Path]:
    rows = [row for row in _read_csv(results_dir / "analysis_phase3" / filename) if row["metric"] == metric]
    values = [
        [float(row[value_column]) for row in rows if row["model"] == model]
        for model in PHASE3_MODELS
    ]
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    artists = ax.boxplot(values, patch_artist=True, showfliers=True)
    ax.set_xticks(np.arange(1, len(PHASE3_MODELS) + 1), PHASE3_MODELS)
    for index, box in enumerate(artists["boxes"]):
        box.set_facecolor(plt.get_cmap("tab10")(index))
        box.set_alpha(0.55)
    ax.axhline(0, color="#555555", linestyle="--", linewidth=0.9)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", color="#e4e4e4", linewidth=0.7)
    ax.text(0.01, -0.19, "Each box summarizes one per-dataset value; it is not a confidence interval.", transform=ax.transAxes, fontsize=8)
    fig.tight_layout()
    return _save_pair(fig, output_dir, stem)


def write_plot_readme(output_dir: Path) -> Path:
    entries = [
        ("phase2_classification_performance_heatmap", "A2 classification per-dataset scores", "Held-out accuracy by dataset and all six Phase 2 models."),
        ("phase2_regression_primary_performance_heatmap", "A2 primary-regression per-dataset scores", "Held-out R² by dataset in the complete six-model cohort."),
        ("phase2_regression_sensitivity_performance_heatmap", "A2 regression-sensitivity per-dataset scores", "Held-out R² for the five-model, 12-dataset cohort."),
        ("phase2_classification_mean_rank", "A4 classification rank uncertainty", "Observed mean rank and dataset-bootstrap interval."),
        ("phase2_regression_primary_mean_rank", "A4 primary-regression rank uncertainty", "Observed mean rank and dataset-bootstrap interval."),
        ("phase2_regression_sensitivity_mean_rank", "A4 regression-sensitivity rank uncertainty", "Observed mean rank and dataset-bootstrap interval."),
        ("phase2_classification_pairwise_effects", "A4 classification pairwise effects", "Median paired effects and bootstrap intervals."),
        ("phase2_regression_primary_pairwise_effects", "A4 primary-regression pairwise effects", "Median paired effects and bootstrap intervals."),
        ("phase2_regression_sensitivity_pairwise_effects", "A4 regression-sensitivity pairwise effects", "Median paired effects and bootstrap intervals."),
        ("phase2_primary_omnibus_tests", "A3 omnibus_results.csv", "Primary-cohort Holm-adjusted Friedman and permutation p-values."),
        ("phase3_noise_classification", "Phase 3 noise_per_dataset.csv", "Dataset-level paired accuracy changes as noise features increase."),
        ("phase3_noise_regression", "Phase 3 noise_per_dataset.csv", "Dataset-level paired R² changes as noise features increase."),
        ("phase3_rotation_classification", "Phase 3 rotation_per_dataset.csv", "Per-dataset accuracy change under rotation versus Gaussianized baseline."),
        ("phase3_rotation_regression", "Phase 3 rotation_per_dataset.csv", "Per-dataset R² change under rotation versus Gaussianized baseline."),
        ("phase3_preprocessing_classification", "Phase 3 preprocessing_per_dataset.csv", "Ordinary versus Gaussianized preprocessing accuracy changes."),
        ("phase3_preprocessing_regression", "Phase 3 preprocessing_per_dataset.csv", "Ordinary versus Gaussianized preprocessing R² changes."),
    ]
    lines = [
        "# Benchmark plots", "", "Every figure is saved as a 300 dpi PNG and vector PDF.",
        "Phase 2 figures use the Phase 2 six-model cohorts. Phase 3 figures use only Random Forest, GBT, XGBoost, MLP, and TabNet; FT-Transformer is excluded.",
        "Noise lines show medians across dataset-level paired changes; shaded regions show interquartile ranges. Rotation and preprocessing boxes summarize per-dataset values. These descriptive spreads are not confidence intervals.",
        "Regression score differences use R² score units. Ailerons remains in the Phase 3 tables and plots. The Phase 2 heatmap color clipping and Ailerons handling are documented in `results/analysis_visualizations/methodology.md`.",
        "", "| Figure stem (PNG and PDF) | Source table(s) | Meaning |", "|---|---|---|",
    ]
    for stem, source, meaning in entries:
        lines.append(f"| `{stem}` | {source} | {meaning} |")
    path = output_dir / "README.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def generate_project_plots(results_dir: str | Path = "results", output_dir: str | Path | None = None) -> tuple[Path, ...]:
    """Create the combined 16-family figure set from existing A2–A4 and Phase 3 CSVs."""
    root = Path(results_dir)
    destination = Path(output_dir) if output_dir is not None else root / "plots"
    destination.mkdir(parents=True, exist_ok=True)
    data = load_visualization_data(root)
    outputs: list[Path] = []
    for cohort in COHORT_SPECS:
        cohort_data = data[cohort]
        outputs.extend(_rename_phase2_pair(plot_performance_heatmap(cohort_data, destination)))
        outputs.extend(_rename_phase2_pair(plot_rank_uncertainty(cohort_data, destination)))
        outputs.extend(_rename_phase2_pair(plot_pairwise_effects(cohort_data, destination)))
    outputs.extend(_plot_omnibus(root, destination))
    outputs.extend(_plot_noise(root, destination, "accuracy"))
    outputs.extend(_plot_noise(root, destination, "r2"))
    for task, label in (("accuracy", "classification"), ("r2", "regression")):
        outputs.extend(_plot_dataset_change(
            root, destination, filename="rotation_per_dataset.csv", metric=task,
            value_column="mean_paired_difference_vs_gaussianized",
            title=f"Phase 3 rotation response · {label}",
            stem=f"phase3_rotation_{label}",
            ylabel=f"Paired change in {('accuracy' if task == 'accuracy' else 'R²')} (rotated − Gaussianized)",
        ))
        outputs.extend(_plot_dataset_change(
            root, destination, filename="preprocessing_per_dataset.csv", metric=task,
            value_column="mean_preprocessing_difference",
            title=f"Phase 3 preprocessing comparison · {label}",
            stem=f"phase3_preprocessing_{label}",
            ylabel=f"Paired change in {('accuracy' if task == 'accuracy' else 'R²')} (Gaussianized − ordinary)",
        ))
    write_plot_readme(destination)
    if len(outputs) != 32:
        raise RuntimeError(f"Expected 16 PNG/PDF figure pairs, wrote {len(outputs)} figure files")
    return tuple(outputs)
