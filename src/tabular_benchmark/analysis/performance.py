"""Descriptive performance tables and within-dataset model comparisons.

Scores come only from validated completed experiment JSON records. Exact score
equality defines a tie; pairwise win/tie/loss counts compare every model to
every other model on each dataset in the relevant common cohort. Dataset ranks
are descending (higher is better), with tied scores receiving the mean of their
occupied ranks.
"""

from __future__ import annotations

import csv
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from tabular_benchmark.analysis.coverage import DEFAULT_MODELS, build_coverage_report
from tabular_benchmark.analysis.io import ResultLoadReport, load_experiment_results


CLASSIFICATION = "classification"
REGRESSION = "regression"
METRICS = {CLASSIFICATION: "accuracy", REGRESSION: "r2"}
OUTPUT_FILENAMES = (
    "classification_per_dataset.csv",
    "classification_rankings.csv",
    "classification_model_summary.csv",
    "regression_primary_per_dataset.csv",
    "regression_primary_rankings.csv",
    "regression_primary_model_summary.csv",
    "regression_sensitivity_per_dataset.csv",
    "regression_sensitivity_rankings.csv",
    "regression_sensitivity_model_summary.csv",
    "regression_incomplete_ft_transformer.csv",
    "methodology.md",
)


@dataclass(frozen=True)
class Comparison:
    """One common-cohort comparison and its serializable tables."""

    name: str
    task: str
    metric: str
    datasets: tuple[str, ...]
    models: tuple[str, ...]
    per_dataset: tuple[dict[str, Any], ...]
    rankings: tuple[dict[str, Any], ...]
    model_summary: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class PerformanceAnalysis:
    comparisons: dict[str, Comparison]
    incomplete_regression_ft: tuple[dict[str, Any], ...]

    @property
    def output_filenames(self) -> tuple[str, ...]:
        return OUTPUT_FILENAMES


def _configured_tasks(results_dir: Path) -> dict[str, str]:
    config_path = results_dir.parent / "configs" / "datasets.toml"
    with config_path.open("rb") as file:
        config = tomllib.load(file)
    datasets = config.get("datasets", {})
    return {
        name: value["task"]
        for name, value in datasets.items()
        if isinstance(value, dict) and value.get("task") in METRICS
    }


def _rank_scores(scores: dict[str, float], models: tuple[str, ...]) -> dict[str, float]:
    """Return 1-based descending average ranks, using exact equality for ties."""
    ordered = sorted(models, key=lambda model: scores[model], reverse=True)
    ranks: dict[str, float] = {}
    start = 0
    while start < len(ordered):
        end = start + 1
        while end < len(ordered) and scores[ordered[end]] == scores[ordered[start]]:
            end += 1
        average_rank = ((start + 1) + end) / 2
        for model in ordered[start:end]:
            ranks[model] = average_rank
        start = end
    return ranks


def _make_comparison(
    *,
    name: str,
    task: str,
    datasets: Iterable[str],
    models: Iterable[str],
    experiments: dict[tuple[str, str], dict[str, Any]],
) -> Comparison:
    dataset_names = tuple(datasets)
    model_names = tuple(models)
    metric = METRICS[task]
    score_field = "test_score"
    per_dataset: list[dict[str, Any]] = []
    rankings: list[dict[str, Any]] = []
    ranks_by_model = {model: [] for model in model_names}
    wtl = {model: {"wins": 0, "ties": 0, "losses": 0} for model in model_names}

    for dataset in dataset_names:
        scores = {
            model: float(experiments[(dataset, model)][score_field])
            for model in model_names
        }
        per_dataset.append({"dataset": dataset, **scores})
        ranks = _rank_scores(scores, model_names)
        for model in model_names:
            ranks_by_model[model].append(ranks[model])
            rankings.append(
                {
                    "dataset": dataset,
                    "model": model,
                    "metric": metric,
                    "score": scores[model],
                    "rank": ranks[model],
                }
            )
            for opponent in model_names:
                if model == opponent:
                    continue
                if scores[model] > scores[opponent]:
                    wtl[model]["wins"] += 1
                elif scores[model] == scores[opponent]:
                    wtl[model]["ties"] += 1
                else:
                    wtl[model]["losses"] += 1

    summary = tuple(
        {
            "model": model,
            "task": task,
            "metric": metric,
            "datasets_included": len(dataset_names),
            "mean_rank": sum(ranks_by_model[model]) / len(dataset_names)
            if dataset_names
            else None,
            **wtl[model],
        }
        for model in model_names
    )
    return Comparison(
        name=name,
        task=task,
        metric=metric,
        datasets=dataset_names,
        models=model_names,
        per_dataset=tuple(per_dataset),
        rankings=tuple(rankings),
        model_summary=summary,
    )


def build_performance_analysis(
    load_report: ResultLoadReport,
    *,
    datasets_by_task: dict[str, Iterable[str]],
    models: Iterable[str] = DEFAULT_MODELS,
    coverage_report: Any | None = None,
) -> PerformanceAnalysis:
    """Create the planned cohorts and descriptive score/rank/W-T-L tables.

    JSON experiment records in ``load_report.experiments`` are authoritative.
    The configured task map determines the expected dataset universe, while
    only datasets complete for every model in a comparison enter its tables.
    """
    model_names = tuple(models)
    experiments = load_report.experiments
    task_datasets = {
        task: tuple(datasets_by_task.get(task, ())) for task in METRICS
    }

    # Refuse to silently analyze around a known malformed or inconsistent score
    # artifact that belongs to a configured experiment slot.
    for issue in load_report.issues:
        if issue.key and issue.key[0] in set(
            task_datasets[CLASSIFICATION] + task_datasets[REGRESSION]
        ):
            raise ValueError(
                f"Resolve loader issue before performance analysis: "
                f"{issue.code} at {issue.source} ({issue.message})"
            )

    for (dataset, model), record in experiments.items():
        if model in model_names and dataset in set(
            task_datasets[CLASSIFICATION] + task_datasets[REGRESSION]
        ):
            if record.get("task") != next(
                task
                for task, names in task_datasets.items()
                if dataset in names
            ):
                raise ValueError(f"Configured task disagrees with JSON for {dataset}/{model}")

    complete = {
        task: tuple(
            dataset
            for dataset in names
            if all((dataset, model) in experiments for model in model_names)
        )
        for task, names in task_datasets.items()
    }
    regression_without_ft = tuple(
        dataset
        for dataset in task_datasets[REGRESSION]
        if all((dataset, model) in experiments for model in model_names if model != "FT-Transformer")
    )

    comparisons = {
        "classification": _make_comparison(
            name="classification",
            task=CLASSIFICATION,
            datasets=complete[CLASSIFICATION],
            models=model_names,
            experiments=experiments,
        ),
        "regression_primary": _make_comparison(
            name="regression_primary",
            task=REGRESSION,
            datasets=complete[REGRESSION],
            models=model_names,
            experiments=experiments,
        ),
        "regression_sensitivity": _make_comparison(
            name="regression_sensitivity",
            task=REGRESSION,
            datasets=regression_without_ft,
            models=tuple(model for model in model_names if model != "FT-Transformer"),
            experiments=experiments,
        ),
    }

    incomplete: list[dict[str, Any]] = []
    if coverage_report is not None:
        for dataset in task_datasets[REGRESSION]:
            if (dataset, "FT-Transformer") in experiments:
                continue
            entry = coverage_report.get(dataset, "FT-Transformer")
            failure = load_report.failures.get((dataset, "FT-Transformer"))
            incomplete.append(
                {
                    "dataset": dataset,
                    "model": "FT-Transformer",
                    "status": entry.status,
                    "reason": entry.reason,
                    "evidence": "; ".join(entry.evidence),
                    "failure_error": failure.get("error", "") if failure else "",
                }
            )
    else:
        for dataset in task_datasets[REGRESSION]:
            if (dataset, "FT-Transformer") not in experiments:
                failure = load_report.failures.get((dataset, "FT-Transformer"))
                incomplete.append(
                    {
                        "dataset": dataset,
                        "model": "FT-Transformer",
                        "status": "failed" if failure else "missing",
                        "reason": failure.get("error", "No completed record") if failure else "No completed record",
                        "evidence": "",
                        "failure_error": failure.get("error", "") if failure else "",
                    }
                )
    return PerformanceAnalysis(comparisons, tuple(incomplete))


def _write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    row_list = list(rows)
    if not row_list:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(row_list[0]))
        writer.writeheader()
        writer.writerows(row_list)


def write_performance_outputs(
    analysis: PerformanceAnalysis,
    output_dir: str | Path,
) -> tuple[Path, ...]:
    """Write descriptive tables and cohort/tie documentation to a dedicated dir."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    filename_map = {
        "classification": "classification",
        "regression_primary": "regression_primary",
        "regression_sensitivity": "regression_sensitivity",
    }
    written: list[Path] = []
    for key, prefix in filename_map.items():
        comparison = analysis.comparisons[key]
        for suffix, rows in (
            ("per_dataset", comparison.per_dataset),
            ("rankings", comparison.rankings),
            ("model_summary", comparison.model_summary),
        ):
            path = destination / f"{prefix}_{suffix}.csv"
            _write_csv(path, rows)
            written.append(path)

    incomplete_path = destination / "regression_incomplete_ft_transformer.csv"
    _write_csv(incomplete_path, analysis.incomplete_regression_ft)
    written.append(incomplete_path)

    lines = [
        "# Descriptive performance analysis",
        "",
        "Completed experiment JSON files are the only source of performance scores. "
        "The score field is `test_score`; classification uses accuracy and regression uses R². "
        "Higher values are better. Trial-level observations are not used.",
        "",
        "Ties are defined by exact equality of the saved numeric test scores. Within each dataset, "
        "descending scores receive 1-based ranks; tied models receive the average of the positions "
        "they occupy. A model's mean rank is the arithmetic mean of its per-dataset ranks across "
        "the datasets in that comparison cohort. Pairwise win/tie/loss counts compare each model with each other model on "
        "each dataset in that cohort. Ties are counted once for each opponent, so counts sum to "
        "datasets × (models − 1) per model.",
        "",
    ]
    for key, comparison in analysis.comparisons.items():
        lines.append(
            f"- `{key}`: {len(comparison.datasets)} datasets, {len(comparison.models)} models; "
            f"metric `{comparison.metric}`."
        )
    lines += [
        "",
        "The classification comparison includes datasets complete for all six models. "
        "The primary regression comparison includes datasets complete for all six models. "
        "The regression sensitivity comparison includes datasets complete for the five models "
        "other than FT-Transformer. The two incomplete FT-Transformer regression runs are listed "
        "separately; no score is imputed.",
        "",
        "No inferential tests, confidence intervals, or p-values are computed in this stage.",
        "",
    ]
    methodology = destination / "methodology.md"
    methodology.write_text("\n".join(lines), encoding="utf-8")
    written.append(methodology)
    return tuple(written)


def analyze_results(
    results_dir: str | Path,
    *,
    output_dir: str | Path | None = None,
    models: Iterable[str] = DEFAULT_MODELS,
) -> tuple[PerformanceAnalysis, tuple[Path, ...]]:
    """Load validated records and write analysis output outside experiment folders."""
    results_path = Path(results_dir)
    load_report = load_experiment_results(results_path)
    tasks = _configured_tasks(results_path)
    datasets_by_task = {
        task: tuple(name for name, dataset_task in tasks.items() if dataset_task == task)
        for task in METRICS
    }
    coverage = build_coverage_report(
        results_path,
        datasets=tuple(tasks),
        models=models,
        load_report=load_report,
    )
    analysis = build_performance_analysis(
        load_report,
        datasets_by_task=datasets_by_task,
        models=models,
        coverage_report=coverage,
    )
    destination = Path(output_dir) if output_dir is not None else results_path / "analysis_descriptive"
    return analysis, write_performance_outputs(analysis, destination)
