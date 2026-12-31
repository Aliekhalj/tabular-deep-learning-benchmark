"""Dataset-level descriptive summaries of completed Phase 3 robustness fits."""
from __future__ import annotations

import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from tabular_benchmark.experiments.phase3 import enumerate_fits

MODELS = ("RandomForest", "GBT", "XGBoost", "MLP", "TabNet")
OUTPUT_DIR = Path("results/analysis_phase3")


def _mean_sd(values: list[float]) -> tuple[float, float | None, int]:
    return statistics.mean(values), (statistics.stdev(values) if len(values) > 1 else None), len(values)


def load_completed_phase3(results_dir: Path = Path("results/phase3")) -> dict[str, dict[str, Any]]:
    """Load the planned five-model result records; FT-Transformer is excluded."""
    fits, _ = enumerate_fits()
    expected = {fit.fit_id: fit for fit in fits if fit.model in MODELS}
    records: dict[str, dict[str, Any]] = {}
    for path in results_dir.glob("**/*.json"):
        if "attempts" in path.parts:
            continue
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"Malformed Phase 3 result {path}: {exc}") from exc
        if not isinstance(record, dict):
            raise ValueError(f"Phase 3 result is not a JSON object: {path}")
        fit_id = record.get("fit_id")
        # This also ignores every FT-Transformer result, since those IDs are
        # outside the explicit five-model analysis plan.
        if fit_id not in expected:
            continue
        fit = expected[fit_id]
        metadata = (
            "experiment", "dataset", "model", "condition", "level",
            "model_seed", "noise_seed", "rotation_seed", "baseline_fit_id",
        )
        for key in metadata:
            if record.get(key) != getattr(fit, key):
                raise ValueError(f"Fit metadata mismatch in {path}: {key}")
        if record.get("status") != "completed":
            raise ValueError(f"Non-completed record in result path: {path}")
        if not isinstance(record.get("score"), (int, float)) or not math.isfinite(record["score"]):
            raise ValueError(f"Invalid held-out score in {path}")
        if fit_id in records:
            raise ValueError(f"Duplicate completed fit id: {fit_id}")
        records[fit_id] = record
    missing = set(expected) - set(records)
    if missing:
        raise ValueError(f"Missing {len(missing)} planned five-model Phase 3 fits")
    return records


def build_phase3_analysis(records: dict[str, dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Build noise, rotation, and preprocessing tables from Phase 3 scores.

    Noise differences are perturbed minus the matching zero-noise score.
    Rotation first averages paired differences and scores across model seeds
    within each rotation, then summarizes the ten rotation-level quantities.
    Preprocessing differences are Gaussianized minus ordinary scores, paired
    by model seed.
    """
    fits, _ = enumerate_fits()
    plan = {fit.fit_id: fit for fit in fits if fit.model in MODELS}
    metrics: dict[tuple[str, str], str] = {}
    noise_groups: dict[tuple[str, str, int], list[tuple[int, float]]] = defaultdict(list)
    noise_baselines: dict[tuple[str, str, int], float] = {}

    for fit_id, record in records.items():
        if fit_id not in plan:
            raise ValueError(f"Record is outside the five-model Phase 3 plan: {fit_id}")
        fit = plan[fit_id]
        metrics[(fit.dataset, fit.model)] = record["metric"]
        if fit.experiment != "noise":
            continue
        key = (fit.dataset, fit.model, fit.noise_seed)
        if fit.condition == "baseline":
            noise_baselines[key] = float(record["score"])
        else:
            noise_groups[(fit.dataset, fit.model, fit.level)].append(
                (fit.noise_seed, float(record["score"]))
            )

    noise_rows: list[dict[str, Any]] = []
    for (dataset, model, level), observations in sorted(noise_groups.items()):
        observations.sort()
        scores = [score for _, score in observations]
        baseline_scores = [noise_baselines[(dataset, model, seed)] for seed, _ in observations]
        differences = [
            score - noise_baselines[(dataset, model, seed)]
            for seed, score in observations
        ]
        mean, sd, n = _mean_sd(scores)
        baseline_mean, baseline_sd, _ = _mean_sd(baseline_scores)
        diff_mean, diff_sd, diff_n = _mean_sd(differences)
        noise_rows.append({
            "dataset": dataset, "model": model, "metric": metrics[(dataset, model)],
            "noise_features": level, "n": n,
            "baseline_scores_by_seed_json": json.dumps([
                {"seed": seed, "score": noise_baselines[(dataset, model, seed)]}
                for seed, _ in observations
            ]),
            "mean_baseline_score": baseline_mean,
            "sample_sd_baseline_score": baseline_sd,
            "scores_by_seed_json": json.dumps([
                {"seed": seed, "score": score} for seed, score in observations
            ]),
            "mean_score": mean, "sample_sd_score": sd, "n_paired": diff_n,
            "paired_differences_by_seed_json": json.dumps([
                {"seed": seed, "difference": difference}
                for (seed, _), difference in zip(observations, differences)
            ]),
            "mean_paired_difference": diff_mean,
            "sample_sd_paired_difference": diff_sd,
        })

    ordinary: dict[tuple[str, str, int], float] = {}
    gaussian: dict[tuple[str, str, int], float] = {}
    rotations: dict[tuple[str, str, int], list[tuple[int, float]]] = defaultdict(list)
    for fit_id, record in records.items():
        fit = plan[fit_id]
        if fit.experiment != "rotation":
            continue
        key = (fit.dataset, fit.model, fit.model_seed)
        if fit.condition == "ordinary_baseline":
            ordinary[key] = float(record["score"])
        elif fit.condition == "gaussianized_baseline":
            gaussian[key] = float(record["score"])
        else:
            rotations[(fit.dataset, fit.model, fit.rotation_seed)].append(
                (fit.model_seed, float(record["score"]))
            )

    rotation_rows: list[dict[str, Any]] = []
    for (dataset, model, rotation_seed), observations in sorted(rotations.items()):
        observations.sort()
        scores = [score for _, score in observations]
        differences = [
            score - gaussian[(dataset, model, model_seed)]
            for model_seed, score in observations
        ]
        mean, sd, n = _mean_sd(scores)
        diff_mean, diff_sd, _ = _mean_sd(differences)
        rotation_rows.append({
            "dataset": dataset, "model": model, "metric": metrics[(dataset, model)],
            "rotation_seed": rotation_seed, "n_model_seeds": n,
            "scores_by_model_seed_json": json.dumps([
                {"model_seed": seed, "score": score} for seed, score in observations
            ]),
            "mean_across_model_seeds": mean,
            "sample_sd_across_model_seeds": sd,
            "paired_differences_vs_gaussianized_json": json.dumps([
                {"model_seed": seed, "difference": difference}
                for (seed, _), difference in zip(observations, differences)
            ]),
            "mean_rotation_difference": diff_mean,
            "sample_sd_rotation_difference_across_model_seeds": diff_sd,
        })

    rotation_groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rotation_rows:
        rotation_groups[(row["dataset"], row["model"])].append(row)
    rotation_summary: list[dict[str, Any]] = []
    for (dataset, model), rows in sorted(rotation_groups.items()):
        means = [row["mean_across_model_seeds"] for row in rows]
        differences = [row["mean_rotation_difference"] for row in rows]
        mean, sd, n = _mean_sd(means)
        diff_mean, diff_sd, diff_n = _mean_sd(differences)
        best = max(rows, key=lambda row: row["mean_across_model_seeds"])
        worst = min(rows, key=lambda row: row["mean_across_model_seeds"])
        rotation_summary.append({
            "dataset": dataset, "model": model, "metric": metrics[(dataset, model)],
            "rotation_count": n, "mean_rotation_level_score": mean,
            "sample_sd_across_rotation_means": sd,
            "best_rotation_seed": best["rotation_seed"],
            "best_rotation_mean_score": best["mean_across_model_seeds"],
            "worst_rotation_seed": worst["rotation_seed"],
            "worst_rotation_mean_score": worst["mean_across_model_seeds"],
            "n_paired_rotations": diff_n,
            "mean_paired_difference_vs_gaussianized": diff_mean,
            "sample_sd_paired_difference_across_rotations": diff_sd,
        })

    preprocessing_groups: dict[tuple[str, str], list[tuple[int, float, float, float]]] = defaultdict(list)
    for dataset, model, seed in sorted(ordinary):
        key = (dataset, model, seed)
        preprocessing_groups[(dataset, model)].append((
            seed, ordinary[key], gaussian[key], gaussian[key] - ordinary[key]
        ))
    preprocessing_rows: list[dict[str, Any]] = []
    for (dataset, model), observations in sorted(preprocessing_groups.items()):
        ordinary_scores = [ordinary_score for _, ordinary_score, _, _ in observations]
        gaussian_scores = [gaussian_score for _, _, gaussian_score, _ in observations]
        differences = [difference for _, _, _, difference in observations]
        ordinary_mean, ordinary_sd, n = _mean_sd(ordinary_scores)
        gaussian_mean, gaussian_sd, _ = _mean_sd(gaussian_scores)
        diff_mean, diff_sd, _ = _mean_sd(differences)
        preprocessing_rows.append({
            "dataset": dataset, "model": model, "metric": metrics[(dataset, model)],
            "n_model_seeds": n,
            "ordinary_scores_by_seed_json": json.dumps([
                {"model_seed": seed, "score": score}
                for seed, score, _, _ in observations
            ]),
            "ordinary_mean_score": ordinary_mean,
            "ordinary_sample_sd_score": ordinary_sd,
            "gaussianized_scores_by_seed_json": json.dumps([
                {"model_seed": seed, "score": score}
                for seed, _, score, _ in observations
            ]),
            "gaussianized_mean_score": gaussian_mean,
            "gaussianized_sample_sd_score": gaussian_sd,
            "paired_differences_by_seed_json": json.dumps([
                {"model_seed": seed, "difference_gaussianized_minus_ordinary": difference}
                for seed, _, _, difference in observations
            ]),
            "mean_preprocessing_difference": diff_mean,
            "sample_sd_preprocessing_difference": diff_sd,
        })

    return {
        "noise_per_dataset": noise_rows,
        "rotation_per_rotation": rotation_rows,
        "rotation_per_dataset": rotation_summary,
        "preprocessing_per_dataset": preprocessing_rows,
    }


def write_phase3_analysis(
    analysis: dict[str, list[dict[str, Any]]], output_dir: Path = OUTPUT_DIR
) -> list[Path]:
    """Write analysis tables and their methodology note to a separate root."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for name, rows in analysis.items():
        path = output_dir / f"{name}.csv"
        fields = list(rows[0]) if rows else []
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        paths.append(path)
    methodology = output_dir / "methodology.md"
    methodology.write_text(
        """# Phase 3 descriptive analysis

The analysis includes Random Forest, Gradient Boosting, XGBoost, MLP, and TabNet across all 23 datasets. All FT-Transformer records are excluded. The `metric` column records the held-out test metric used by each fit (accuracy for classification and R² for regression); higher is better.

For noise, each nonzero condition is paired with its same-dataset, same-model, same-seed zero-noise fit. Differences are perturbed minus baseline. Score and paired-difference means and sample standard deviations are calculated across the five seeds. Raw seed-level scores and differences are retained in JSON-valued CSV cells.

For rotation, scores and paired differences to the matching Gaussianized baseline are first summarized across the three model seeds within each rotation. The ten rotation-level means are then summarized with a mean and sample standard deviation. The per-dataset table includes the best and worst rotation means. All 30 raw scores and paired differences are retained in the per-rotation table.

For preprocessing, ordinary and Gaussianized unrotated fits are paired by model seed. Their raw scores, means, sample standard deviations, and the Gaussianized-minus-ordinary score differences are reported separately from rotation effects.

These are descriptive summaries across the specified seeds and rotations. They are not confidence intervals or hypothesis tests. No new experiments were run, and original result files were not modified.
""",
        encoding="utf-8",
    )
    paths.append(methodology)
    return paths
