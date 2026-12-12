"""Build a dataset-by-model run-coverage report from saved evidence.

Status precedence for each expected key is:

1. ``artifact_problem`` if any key-specific malformed, duplicate, path-mismatch,
   summary inconsistency, completed/failed conflict, or failure/interruption
   conflict exists.
2. ``completed`` for one valid completed JSON with no key-specific problem.
3. ``failed`` for one valid, path-consistent failure JSON and no other evidence.
4. ``interrupted`` for the project-documented superconduct outage, only when
   the decision record and a partial-trial log corroborate it.
5. ``missing`` when none of the above evidence exists.

Global diagnostics (for example, an absent summary file or an unexpected
unkeyed file) remain visible in ``load_report`` but do not invalidate otherwise
valid JSON records. A per-key summary mismatch does invalidate that key's
coverage status pending reconciliation.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from tabular_benchmark.analysis.io import ArtifactIssue, ResultLoadReport, load_experiment_results


DEFAULT_MODELS = (
    "RandomForest",
    "GBT",
    "XGBoost",
    "MLP",
    "FT-Transformer",
    "TabNet",
)

COVERAGE_STATUSES = (
    "completed",
    "failed",
    "interrupted",
    "missing",
    "artifact_problem",
)

CoverageKey = tuple[str, str]


@dataclass(frozen=True)
class CoverageEntry:
    dataset: str
    model: str
    status: str
    reason: str = ""
    evidence: tuple[str, ...] = ()
    problem_codes: tuple[str, ...] = ()


@dataclass
class CoverageReport:
    """Coverage for every requested dataset/model pair.

    ``load_report`` retains global and per-artifact diagnostics, including
    unexpected files and summary schema problems.
    """

    datasets: tuple[str, ...]
    models: tuple[str, ...]
    entries: list[CoverageEntry]
    load_report: ResultLoadReport
    unexpected_combinations: tuple[CoverageKey, ...] = ()

    @property
    def counts(self) -> dict[str, int]:
        counts = {status: 0 for status in COVERAGE_STATUSES}
        for entry in self.entries:
            counts[entry.status] += 1
        return counts

    @property
    def diagnostics(self) -> tuple[ArtifactIssue, ...]:
        """All loader findings, including global issues without a grid cell."""
        return tuple(self.load_report.issues)

    def get(self, dataset: str, model: str) -> CoverageEntry:
        for entry in self.entries:
            if entry.dataset == dataset and entry.model == model:
                return entry
        raise KeyError((dataset, model))

    def to_dict(self) -> dict:
        return {
            "datasets": list(self.datasets),
            "models": list(self.models),
            "counts": self.counts,
            "entries": [
                {
                    "dataset": entry.dataset,
                    "model": entry.model,
                    "status": entry.status,
                    "reason": entry.reason,
                    "evidence": list(entry.evidence),
                    "problem_codes": list(entry.problem_codes),
                }
                for entry in self.entries
            ],
            "unexpected_combinations": [list(key) for key in self.unexpected_combinations],
            "diagnostics": [
                {
                    "code": issue.code,
                    "message": issue.message,
                    "source": issue.source,
                    "key": list(issue.key) if issue.key else None,
                }
                for issue in self.diagnostics
            ],
        }

    def format_summary(self) -> str:
        """Return a concise summary with evidence paths for non-complete runs."""
        lines = [
            f"Coverage: {len(self.datasets)} datasets × {len(self.models)} models "
            f"= {len(self.entries)} planned combinations",
            "Counts: " + ", ".join(
                f"{status}={self.counts[status]}" for status in COVERAGE_STATUSES
            ),
        ]
        for entry in self.entries:
            if entry.status == "completed":
                continue
            suffix = f" — {entry.reason}" if entry.reason else ""
            lines.append(f"{entry.dataset} / {entry.model}: {entry.status}{suffix}")
            if entry.problem_codes:
                lines.append("  Problem codes: " + ", ".join(entry.problem_codes))
            if entry.evidence:
                lines.append("  Evidence: " + "; ".join(entry.evidence))
        if self.unexpected_combinations:
            lines.append(
                "Unexpected combinations: "
                + ", ".join(
                    f"{dataset}/{model}"
                    for dataset, model in self.unexpected_combinations
                )
            )
        global_issues = [issue for issue in self.diagnostics if issue.key is None]
        if global_issues:
            lines.append(f"Global artifact diagnostics: {len(global_issues)}")
            for issue in global_issues:
                lines.append(f"  {issue.code}: {issue.source} — {issue.message}")
        return "\n".join(lines)


def _configured_datasets(results_dir: Path) -> tuple[str, ...]:
    config_path = results_dir.parent / "configs" / "datasets.toml"
    if not config_path.exists():
        raise FileNotFoundError(
            "Could not find configs/datasets.toml next to results directory; "
            "pass datasets explicitly"
        )
    with config_path.open("rb") as file:
        config = tomllib.load(file)
    datasets = config.get("datasets")
    if not isinstance(datasets, dict) or not datasets:
        raise ValueError(f"No [datasets.*] definitions found in {config_path}")
    return tuple(datasets)


def _key_from_issue(issue: ArtifactIssue, results_dir: Path) -> CoverageKey | None:
    if issue.key:
        return issue.key
    for subdir in ("experiments", "failures"):
        base = results_dir / subdir
        try:
            relative = Path(issue.source).relative_to(base)
        except ValueError:
            continue
        if len(relative.parts) == 2 and relative.suffix.lower() == ".json":
            return relative.parts[0], relative.stem
    return None


def _interruption_evidence(results_dir: Path) -> dict[CoverageKey, tuple[str, ...]]:
    """Find evidence for this project's documented superconduct outage.

    The documentation and a partial FT-Transformer trial log are both
    required. The exact source paths are returned and shown in coverage output.
    This detector intentionally does not generalize to other datasets/models.
    """
    project_dir = results_dir.parent
    decisions_path = project_dir / "docs" / "decisions.md"
    logs_dir = project_dir / "logs"
    if not decisions_path.exists() or not logs_dir.exists():
        return {}
    try:
        decisions = decisions_path.read_text(encoding="utf-8", errors="replace").lower()
    except OSError:
        return {}

    if not all(token in decisions for token in ("superconduct", "power outage", "interrupted")):
        return {}

    key = ("superconduct", "FT-Transformer")
    progress_files: list[str] = []
    completion_seen = False
    for path in sorted(logs_dir.rglob("*.log")):
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").lower().splitlines()
        except OSError:
            continue
        if any(
            "superconduct" in line
            and "trial:" in line
            and ("ft_transformer" in line or "ft-transformer" in line)
            for line in lines
        ):
            progress_files.append(str(path))
        if any("finished superconduct / ft-transformer" in line for line in lines):
            completion_seen = True

    if not progress_files or completion_seen:
        return {}
    return {key: (str(decisions_path), *progress_files)}


def _key_issues(report: ResultLoadReport, key: CoverageKey) -> list[ArtifactIssue]:
    return [issue for issue in report.issues if issue.key == key]


def build_coverage_report(
    results_dir: str | Path,
    *,
    datasets: Iterable[str] | None = None,
    models: Iterable[str] = DEFAULT_MODELS,
    load_report: ResultLoadReport | None = None,
) -> CoverageReport:
    """Classify every expected dataset/model combination using explicit precedence."""
    results_path = Path(results_dir)
    dataset_names = tuple(datasets) if datasets is not None else _configured_datasets(results_path)
    model_names = tuple(models)
    if not dataset_names or len(set(dataset_names)) != len(dataset_names):
        raise ValueError("datasets must be non-empty and unique")
    if not model_names or len(set(model_names)) != len(model_names):
        raise ValueError("models must be non-empty and unique")

    loaded = load_report or load_experiment_results(results_path)
    interruptions = _interruption_evidence(results_path)
    expected = {(dataset, model) for dataset in dataset_names for model in model_names}

    entries: list[CoverageEntry] = []
    for dataset in dataset_names:
        for model in model_names:
            key = (dataset, model)
            has_completed = key in loaded.experiments or key in loaded.duplicate_experiments
            has_failed = key in loaded.failures or key in loaded.duplicate_failures
            issues = _key_issues(loaded, key)
            problem_codes = {issue.code for issue in issues}

            if key in loaded.duplicate_experiments:
                problem_codes.add("duplicate_completed_records")
            if key in loaded.duplicate_failures:
                problem_codes.add("duplicate_failure_records")
            if has_completed and has_failed:
                problem_codes.add("completed_and_failed_evidence")
            if has_failed and key in interruptions:
                problem_codes.add("failure_and_interruption_evidence")

            if problem_codes:
                evidence = [issue.source for issue in issues]
                if key in loaded.experiments:
                    evidence.append(
                        str(results_path / "experiments" / dataset / f"{model}.json")
                    )
                if key in loaded.failures:
                    evidence.append(
                        str(results_path / "failures" / dataset / f"{model}.json")
                    )
                evidence.extend(loaded.duplicate_experiments.get(key, []))
                evidence.extend(loaded.duplicate_failures.get(key, []))
                if key in interruptions:
                    evidence.extend(interruptions[key])
                reason = "Conflicting, duplicate, or invalid artifacts require review."
                status = "artifact_problem"
                entry = CoverageEntry(
                    dataset=dataset,
                    model=model,
                    status=status,
                    reason=reason,
                    evidence=tuple(dict.fromkeys(evidence)),
                    problem_codes=tuple(sorted(problem_codes)),
                )
            elif key in loaded.experiments:
                entry = CoverageEntry(dataset, model, "completed")
            elif key in loaded.failures:
                error = str(loaded.failures[key].get("error", "recorded failure"))
                if "cuda" in error.lower() and "out of memory" in error.lower():
                    reason = "Recorded CUDA out-of-memory failure during tuning."
                else:
                    reason = error
                path = results_path / "failures" / dataset / f"{model}.json"
                entry = CoverageEntry(
                    dataset,
                    model,
                    "failed",
                    reason,
                    evidence=(str(path),),
                )
            elif key in interruptions:
                entry = CoverageEntry(
                    dataset,
                    model,
                    "interrupted",
                    "Tuning was interrupted by a documented power outage; no completed result exists.",
                    evidence=interruptions[key],
                )
            else:
                entry = CoverageEntry(
                    dataset,
                    model,
                    "missing",
                    "No completed result, failure record, or documented interruption evidence was found.",
                )
            entries.append(entry)

    observed = (
        set(loaded.experiments)
        | set(loaded.failures)
        | set(loaded.duplicate_experiments)
        | set(loaded.duplicate_failures)
        | {
            key
            for issue in loaded.issues
            if (key := issue.key or _key_from_issue(issue, results_path)) is not None
        }
        | {
            (row["dataset"], row["model"])
            for row in loaded.summary_rows
            if row.get("dataset") and row.get("model")
        }
    )
    unexpected = tuple(sorted(observed - expected))
    return CoverageReport(
        datasets=dataset_names,
        models=model_names,
        entries=entries,
        load_report=loaded,
        unexpected_combinations=unexpected,
    )
