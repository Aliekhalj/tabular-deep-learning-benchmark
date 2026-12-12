"""Read and validate experiment artifacts without changing them.

Completed experiment JSON files are the primary records. ``summary.csv`` is
loaded only to cross-check those records and to make omissions explicit.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any


SUMMARY_FIELDS = (
    "dataset",
    "task",
    "model",
    "selection_metric",
    "best_validation_score",
    "test_score",
    "best_trial_number",
    "tuning_duration_seconds",
    "refit_duration_seconds",
    "total_duration_seconds",
    "status",
)

EXPERIMENT_FIELDS = (
    "status",
    "dataset",
    "task",
    "model",
    "selection_metric",
    "best_validation_score",
    "test_score",
    "best_trial_number",
    "tuning_duration_seconds",
    "refit_duration_seconds",
    "total_duration_seconds",
    "best_config",
    "dataset_metadata",
    "tuning_result",
)

FAILURE_FIELDS = ("status", "dataset", "task", "model", "error")
TRIAL_FIELDS = (
    "trial_number",
    "config",
    "status",
    "best_epoch",
    "best_validation_loss",
    "epochs_trained",
    "history",
    "validation_score",
    "error",
    "duration_seconds",
)

MODEL_IDENTIFIERS = {
    "RandomForest": "RandomForest",
    "GBT": "GBT",
    "XGBoost": "XGBoost",
    "MLP": "MLP",
    "FT-Transformer": "ft_transformer",
    "TabNet": "tabnet",
}

ExperimentKey = tuple[str, str]


@dataclass(frozen=True)
class ArtifactIssue:
    """A file-level validation problem or cross-artifact inconsistency."""

    code: str
    message: str
    source: str
    key: ExperimentKey | None = None


@dataclass
class ResultLoadReport:
    """Validated artifacts and all issues found while loading them."""

    results_dir: Path
    experiments: dict[ExperimentKey, dict[str, Any]] = field(default_factory=dict)
    failures: dict[ExperimentKey, dict[str, Any]] = field(default_factory=dict)
    summary_rows: list[dict[str, str]] = field(default_factory=list)
    malformed_experiments: list[ArtifactIssue] = field(default_factory=list)
    malformed_failures: list[ArtifactIssue] = field(default_factory=list)
    duplicate_experiments: dict[ExperimentKey, list[str]] = field(
        default_factory=dict
    )
    duplicate_failures: dict[ExperimentKey, list[str]] = field(
        default_factory=dict
    )
    unexpected_files: list[ArtifactIssue] = field(default_factory=list)
    inconsistencies: list[ArtifactIssue] = field(default_factory=list)

    @property
    def issues(self) -> list[ArtifactIssue]:
        """Return every reported issue in a stable, convenient collection."""
        return [
            *self.malformed_experiments,
            *self.malformed_failures,
            *self.unexpected_files,
            *self.inconsistencies,
            *[
                ArtifactIssue(
                    code="duplicate_experiment",
                    message=(
                        f"Duplicate experiment key {key!r} appears in: "
                        + ", ".join(paths)
                    ),
                    source="; ".join(paths),
                    key=key,
                )
                for key, paths in sorted(self.duplicate_experiments.items())
            ],
            *[
                ArtifactIssue(
                    code="duplicate_failure",
                    message=(
                        f"Duplicate failure key {key!r} appears in: "
                        + ", ".join(paths)
                    ),
                    source="; ".join(paths),
                    key=key,
                )
                for key, paths in sorted(self.duplicate_failures.items())
            ],
        ]

    @property
    def is_consistent(self) -> bool:
        return not self.issues


def _is_number(value: Any) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, ValueError):
        return False


def _is_integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _key_from_record(record: Any) -> ExperimentKey | None:
    if not isinstance(record, dict):
        return None
    dataset, model = record.get("dataset"), record.get("model")
    if isinstance(dataset, str) and dataset and isinstance(model, str) and model:
        return dataset, model
    return None


def _key_from_path(path: Path, base: Path) -> ExperimentKey | None:
    try:
        relative = path.relative_to(base)
    except ValueError:
        return None
    if len(relative.parts) != 2 or path.suffix.lower() != ".json":
        return None
    dataset, model = relative.parts[0], path.stem
    if dataset and model:
        return dataset, model
    return None


def _validate_score(value: Any, task: str, field_name: str) -> list[str]:
    if not _is_number(value):
        return [f"{field_name} must be a finite number"]
    if task == "classification" and not 0.0 <= float(value) <= 1.0:
        return [f"{field_name} accuracy must be between 0 and 1"]
    return []


def _validate_trials(
    trials: Any,
    task: str,
    model: str | None,
    best_trial_number: Any,
) -> list[str]:
    errors: list[str] = []
    if not isinstance(trials, list) or not trials:
        return ["tuning_result.trials must be a non-empty list"]

    numbers: list[int] = []
    selected_trials: list[dict[str, Any]] = []
    for index, trial in enumerate(trials):
        prefix = f"tuning_result.trials[{index}]"
        if not isinstance(trial, dict):
            errors.append(f"{prefix} must be an object")
            continue
        absent = [name for name in TRIAL_FIELDS if name not in trial]
        if absent:
            errors.append(f"{prefix} missing fields: {', '.join(absent)}")

        number = trial.get("trial_number")
        if not _is_integer(number) or number < 1:
            errors.append(f"{prefix}.trial_number must be a positive integer")
        else:
            numbers.append(number)
            if number == best_trial_number:
                selected_trials.append(trial)

        if not isinstance(trial.get("config"), dict):
            errors.append(f"{prefix}.config must be an object")
        status = trial.get("status")
        if not isinstance(status, str) or status not in {"success", "failed"}:
            errors.append(f"{prefix}.status must be 'success' or 'failed'")
        if not _is_integer(trial.get("epochs_trained")) or trial.get(
            "epochs_trained", -1
        ) < 0:
            errors.append(f"{prefix}.epochs_trained must be a non-negative integer")
        duration = trial.get("duration_seconds")
        if not _is_number(duration) or duration < 0:
            errors.append(f"{prefix}.duration_seconds must be finite and non-negative")

        best_epoch = trial.get("best_epoch")
        if best_epoch is not None and (
            not _is_integer(best_epoch) or best_epoch < 1
        ):
            errors.append(f"{prefix}.best_epoch must be null or a positive integer")
        best_loss = trial.get("best_validation_loss")
        if best_loss is not None and not _is_number(best_loss):
            errors.append(f"{prefix}.best_validation_loss must be null or finite numeric")
        if (best_epoch is None) != (best_loss is None):
            errors.append(
                f"{prefix}.best_epoch and best_validation_loss must both be null or present"
            )
        if _is_integer(best_epoch) and _is_integer(trial.get("epochs_trained")):
            if best_epoch > trial["epochs_trained"]:
                errors.append(f"{prefix}.best_epoch exceeds epochs_trained")

        score = trial.get("validation_score")
        error = trial.get("error")
        history = trial.get("history")
        if status == "success":
            errors.extend(_validate_score(score, task, f"{prefix}.validation_score"))
            if error is not None:
                errors.append(f"{prefix}.error must be null for a successful trial")
            if model in {"MLP", "FT-Transformer", "TabNet"}:
                if best_epoch is None or best_loss is None:
                    errors.append(
                        f"{prefix} neural success must include best_epoch and "
                        "best_validation_loss"
                    )
                if not isinstance(history, dict) or not history:
                    errors.append(f"{prefix} neural success must include loss history")
                if _is_integer(trial.get("epochs_trained")) and trial["epochs_trained"] < 1:
                    errors.append(f"{prefix} neural success must train at least one epoch")
            elif model in {"RandomForest", "GBT", "XGBoost"}:
                if best_epoch is not None or best_loss is not None or history:
                    errors.append(
                        f"{prefix} tree-model trial must not contain neural epoch history"
                    )
                if trial.get("epochs_trained") != 0:
                    errors.append(f"{prefix} tree-model epochs_trained must be zero")
        elif status == "failed":
            if score is not None:
                errors.append(f"{prefix}.validation_score must be null for a failed trial")
            if not isinstance(error, str) or not error:
                errors.append(f"{prefix}.error must be a non-empty string for a failed trial")

        if not isinstance(history, dict):
            errors.append(f"{prefix}.history must be an object")
        elif history:
            if set(history) != {"train_loss", "val_loss"}:
                errors.append(
                    f"{prefix}.history must be empty or contain train_loss and val_loss"
                )
            else:
                train_loss, val_loss = history["train_loss"], history["val_loss"]
                for name, values in (("train_loss", train_loss), ("val_loss", val_loss)):
                    if not isinstance(values, list) or any(
                        not _is_number(value) for value in values
                    ):
                        errors.append(
                            f"{prefix}.history.{name} must be a list of finite numbers"
                        )
                if isinstance(train_loss, list) and isinstance(val_loss, list):
                    if len(train_loss) != len(val_loss):
                        errors.append(f"{prefix}.history loss lists must have equal lengths")
                    if best_epoch is None:
                        errors.append(f"{prefix} with loss history must have best_epoch")
                    elif _is_integer(best_epoch) and best_epoch > len(val_loss):
                        errors.append(f"{prefix}.best_epoch exceeds validation history length")

    if len(numbers) != len(set(numbers)):
        errors.append("tuning_result.trials contains duplicate trial_number values")
    if len(selected_trials) != 1:
        errors.append("selected trial must occur exactly once in tuning_result.trials")
    elif selected_trials[0].get("status") != "success":
        errors.append("selected tuning trial must have status 'success'")
    return errors


def _validate_experiment(record: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(record, dict):
        return ["top-level JSON value must be an object"]

    missing = [field for field in EXPERIMENT_FIELDS if field not in record]
    if missing:
        errors.append(f"missing required fields: {', '.join(missing)}")

    if record.get("status") != "completed":
        errors.append("status must be 'completed' in experiments/")
    for name in ("dataset", "model"):
        if not isinstance(record.get(name), str) or not record.get(name):
            errors.append(f"{name} must be a non-empty string")
    task = record.get("task")
    if not isinstance(task, str) or task not in {"classification", "regression"}:
        errors.append("task must be 'classification' or 'regression'")

    expected_metric = {
        "classification": "accuracy",
        "regression": "r2",
    }.get(task) if isinstance(task, str) else None
    if not isinstance(record.get("selection_metric"), str):
        errors.append("selection_metric must be a string")
    elif expected_metric and record["selection_metric"] != expected_metric:
        errors.append(
            f"selection_metric must be {expected_metric!r} for "
            f"{record.get('task')}"
        )

    if isinstance(task, str):
        for name in ("best_validation_score", "test_score"):
            errors.extend(_validate_score(record.get(name), task, name))
    else:
        for name in ("best_validation_score", "test_score"):
            if not _is_number(record.get(name)):
                errors.append(f"{name} must be a finite number")
    if not _is_integer(record.get("best_trial_number")) or record.get(
        "best_trial_number", 0
    ) < 1:
        errors.append("best_trial_number must be a positive integer")
    for name in (
        "tuning_duration_seconds",
        "refit_duration_seconds",
        "total_duration_seconds",
    ):
        value = record.get(name)
        if not _is_number(value) or value < 0:
            errors.append(f"{name} must be a finite, non-negative number")

    if not isinstance(record.get("best_config"), dict):
        errors.append("best_config must be an object")

    metadata = record.get("dataset_metadata")
    if not isinstance(metadata, dict):
        errors.append("dataset_metadata must be an object")
    else:
        for name in ("openml_id", "n_samples", "n_features"):
            if not _is_integer(metadata.get(name)) or metadata.get(name, 0) < 1:
                errors.append(f"dataset_metadata.{name} must be a positive integer")
        if not isinstance(metadata.get("target_name"), str):
            errors.append("dataset_metadata.target_name must be a string")
        feature_names = metadata.get("feature_names")
        if not isinstance(feature_names, list) or not all(
            isinstance(name, str) for name in feature_names
        ):
            errors.append("dataset_metadata.feature_names must be a list of strings")
        elif _is_integer(metadata.get("n_features")) and len(feature_names) != metadata[
            "n_features"
        ]:
            errors.append("dataset_metadata.feature_names length must match n_features")
        feature_types = metadata.get("feature_types")
        if not isinstance(feature_types, dict) or not all(
            isinstance(name, str)
            and isinstance(value, str)
            and value in {"numeric", "nominal"}
            for name, value in (feature_types.items() if isinstance(feature_types, dict) else [])
        ):
            errors.append(
                "dataset_metadata.feature_types must map feature names to "
                "'numeric' or 'nominal'"
            )

    tuning = record.get("tuning_result")
    if not isinstance(tuning, dict):
        errors.append("tuning_result must be an object")
    else:
        required_tuning = (
            "model_name",
            "best_config",
            "task",
            "trials",
            "best_trial_number",
            "best_validation_score",
            "selection_metric",
            "duration_seconds",
        )
        absent = [name for name in required_tuning if name not in tuning]
        if absent:
            errors.append(
                "tuning_result missing required fields: " + ", ".join(absent)
            )
        if tuning.get("task") != record.get("task"):
            errors.append("tuning_result.task does not match task")
        model_name = record.get("model")
        expected_model_identifier = (
            MODEL_IDENTIFIERS.get(model_name)
            if isinstance(model_name, str)
            else None
        )
        if expected_model_identifier and tuning.get("model_name") != expected_model_identifier:
            errors.append(
                "tuning_result.model_name does not match the model identifier"
            )
        if tuning.get("selection_metric") != record.get("selection_metric"):
            errors.append(
                "tuning_result.selection_metric does not match selection_metric"
            )
        if tuning.get("best_trial_number") != record.get("best_trial_number"):
            errors.append(
                "tuning_result.best_trial_number does not match best_trial_number"
            )
        if not isinstance(tuning.get("best_config"), dict):
            errors.append("tuning_result.best_config must be an object")
        elif isinstance(record.get("best_config"), dict) and tuning["best_config"] != record["best_config"]:
            errors.append("tuning_result.best_config does not match best_config")
        if not _is_number(tuning.get("best_validation_score")):
            errors.append(
                "tuning_result.best_validation_score must be a finite number"
            )
        elif _is_number(record.get("best_validation_score")) and not math.isclose(
            tuning["best_validation_score"],
            record["best_validation_score"],
            rel_tol=1e-9,
            abs_tol=1e-12,
        ):
            errors.append(
                "tuning_result.best_validation_score does not match "
                "best_validation_score"
            )
        if not _is_number(tuning.get("duration_seconds")) or tuning.get(
            "duration_seconds", -1
        ) < 0:
            errors.append(
                "tuning_result.duration_seconds must be finite and non-negative"
            )
        errors.extend(
            _validate_trials(
                tuning.get("trials"),
                task if isinstance(task, str) else "regression",
                record.get("model") if isinstance(record.get("model"), str) else None,
                record.get("best_trial_number"),
            )
        )

    # Optional aliases are written by the current runner; if present, they must
    # agree with the canonical fields.
    if "dataset_name" in record and record["dataset_name"] != record.get("dataset"):
        errors.append("dataset_name does not match dataset")
    if "model_name" in record:
        model_name = record.get("model")
        expected_model_identifier = (
            MODEL_IDENTIFIERS.get(model_name)
            if isinstance(model_name, str)
            else None
        )
        if expected_model_identifier and record["model_name"] != expected_model_identifier:
            errors.append("model_name does not match the configured model identifier")

    return errors


def _validate_failure(record: Any) -> list[str]:
    if not isinstance(record, dict):
        return ["top-level JSON value must be an object"]
    errors = [f"missing required fields: {', '.join(missing)}"] if (
        missing := [field for field in FAILURE_FIELDS if field not in record]
    ) else []
    if record.get("status") != "failed":
        errors.append("status must be 'failed' in failures/")
    for name in ("dataset", "model", "error"):
        if not isinstance(record.get(name), str) or not record.get(name):
            errors.append(f"{name} must be a non-empty string")
    task = record.get("task")
    if not isinstance(task, str) or task not in {"classification", "regression"}:
        errors.append("task must be 'classification' or 'regression'")
    if "failed_at" in record:
        timestamp = record["failed_at"]
        if not isinstance(timestamp, str) or not timestamp:
            errors.append("failed_at must be a non-empty ISO-8601 string when present")
        else:
            try:
                datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
            except ValueError:
                errors.append("failed_at must be a valid ISO-8601 timestamp")
    if "total_duration_seconds" in record:
        duration = record["total_duration_seconds"]
        if not _is_number(duration) or duration < 0:
            errors.append(
                "total_duration_seconds must be finite and non-negative when present"
            )
    return errors


def _read_json(path: Path) -> tuple[Any | None, str | None]:
    try:
        with path.open(encoding="utf-8") as file:
            return json.load(file), None
    except (OSError, UnicodeError, json.JSONDecodeError, RecursionError) as error:
        return None, f"could not read JSON: {error}"


def _record_issue(
    code: str,
    message: str,
    path: Path,
    key: ExperimentKey | None = None,
) -> ArtifactIssue:
    return ArtifactIssue(code=code, message=message, source=str(path), key=key)


def _artifact_json_files(
    report: ResultLoadReport,
    root: Path,
    *,
    category: str,
) -> list[Path]:
    if not root.exists():
        if category == "experiment":
            report.inconsistencies.append(
                _record_issue(
                    "missing_experiment_directory",
                    "experiments/ directory does not exist",
                    root,
                )
            )
        return []
    if not root.is_dir():
        report.inconsistencies.append(
            _record_issue(
                f"invalid_{category}_directory",
                f"{root.name}/ exists but is not a directory",
                root,
            )
        )
        return []

    files: list[Path] = []
    for path in sorted(root.rglob("*")):
        relative_to_results = path.relative_to(report.results_dir)
        if "smoke_test_archive" in relative_to_results.parts:
            continue
        if any(part.startswith(".") for part in relative_to_results.parts):
            continue
        try:
            if not path.is_file():
                continue
        except OSError as error:
            report.unexpected_files.append(
                _record_issue(
                    f"unreadable_{category}_path",
                    str(error),
                    path,
                )
            )
            continue
        if path.suffix.lower() == ".json":
            files.append(path)
        else:
            report.unexpected_files.append(
                _record_issue(
                    f"unexpected_{category}_file",
                    "non-JSON file found in experiment artifact directory; "
                    "it was not treated as a result",
                    path,
                )
            )
    return files


def _load_experiments(report: ResultLoadReport) -> None:
    root = report.results_dir / "experiments"
    grouped: dict[ExperimentKey, list[tuple[Path, dict[str, Any]]]] = {}
    declared: dict[ExperimentKey, list[str]] = {}
    for path in _artifact_json_files(report, root, category="experiment"):
        path_key = _key_from_path(path, root)
        value, parse_error = _read_json(path)
        if parse_error:
            report.malformed_experiments.append(
                _record_issue("malformed_json", parse_error, path, path_key)
            )
            continue

        errors = _validate_experiment(value)
        if errors:
            report.malformed_experiments.append(
                _record_issue("invalid_experiment", "; ".join(errors), path, path_key)
            )
        if path_key is None:
            report.malformed_experiments.append(
                _record_issue(
                    "invalid_experiment_path",
                    "expected experiments/<dataset>/<model>.json",
                    path,
                )
            )
            continue
        actual_key = _key_from_record(value)
        if actual_key is not None:
            declared.setdefault(actual_key, []).append(str(path))
        if actual_key is not None and actual_key != path_key:
            report.inconsistencies.append(
                _record_issue(
                    "experiment_path_mismatch",
                    f"record key {actual_key!r} does not match file location "
                    f"{path_key!r}; record quarantined",
                    path,
                    path_key,
                )
            )
            continue
        if isinstance(value, dict):
            grouped.setdefault(path_key, []).append((path, value))

    for key, paths in declared.items():
        if len(paths) > 1:
            report.duplicate_experiments[key] = paths
            grouped.pop(key, None)

    for key, items in grouped.items():
        if len(items) > 1:
            report.duplicate_experiments[key] = [str(path) for path, _ in items]
            continue
        path, record = items[0]
        if not _validate_experiment(record):
            report.experiments[key] = record


def _load_failures(report: ResultLoadReport) -> None:
    root = report.results_dir / "failures"
    grouped: dict[ExperimentKey, list[tuple[Path, dict[str, Any]]]] = {}
    declared: dict[ExperimentKey, list[str]] = {}
    for path in _artifact_json_files(report, root, category="failure"):
        path_key = _key_from_path(path, root)
        value, parse_error = _read_json(path)
        if parse_error:
            report.malformed_failures.append(
                _record_issue("malformed_failure_json", parse_error, path, path_key)
            )
            continue
        errors = _validate_failure(value)
        if errors:
            report.malformed_failures.append(
                _record_issue("invalid_failure", "; ".join(errors), path, path_key)
            )
        if path_key is None:
            report.malformed_failures.append(
                _record_issue(
                    "invalid_failure_path",
                    "expected failures/<dataset>/<model>.json",
                    path,
                )
            )
            continue
        actual_key = _key_from_record(value)
        if actual_key is not None:
            declared.setdefault(actual_key, []).append(str(path))
        if actual_key is not None and actual_key != path_key:
            report.inconsistencies.append(
                _record_issue(
                    "failure_path_mismatch",
                    f"failure record key {actual_key!r} does not match file "
                    f"location {path_key!r}; record quarantined",
                    path,
                    path_key,
                )
            )
            continue
        if isinstance(value, dict):
            grouped.setdefault(path_key, []).append((path, value))
    for key, paths in declared.items():
        if len(paths) > 1:
            report.duplicate_failures[key] = paths
            grouped.pop(key, None)
    for key, items in grouped.items():
        if len(items) > 1:
            report.duplicate_failures[key] = [str(path) for path, _ in items]
            continue
        path, record = items[0]
        if not _validate_failure(record):
            report.failures[key] = record


def _parse_summary(report: ResultLoadReport) -> None:
    path = report.results_dir / "summary.csv"
    if not path.exists():
        report.inconsistencies.append(
            _record_issue("missing_summary", "summary.csv does not exist", path)
        )
        return
    try:
        with path.open(encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            fields = reader.fieldnames or []
            missing = [name for name in SUMMARY_FIELDS if name not in fields]
            duplicates = sorted({name for name in fields if fields.count(name) > 1})
            if missing:
                report.inconsistencies.append(
                    _record_issue(
                        "summary_missing_columns",
                        "summary.csv missing columns: " + ", ".join(missing),
                        path,
                    )
                )
                return
            if duplicates:
                report.inconsistencies.append(
                    _record_issue(
                        "summary_duplicate_columns",
                        "summary.csv has duplicate columns: " + ", ".join(duplicates),
                        path,
                    )
                )
                return
            for line_number, row in enumerate(reader, start=2):
                if None in row or any(value is None for value in row.values()):
                    report.inconsistencies.append(
                        _record_issue(
                            "summary_malformed_row",
                            f"row {line_number} has a different number of fields than the header",
                            path,
                        )
                    )
                    continue
                if not row.get("dataset") or not row.get("model"):
                    report.inconsistencies.append(
                        _record_issue(
                            "summary_malformed_row",
                            f"row {line_number} has an empty dataset or model",
                            path,
                        )
                    )
                    continue
                row["__line__"] = str(line_number)
                report.summary_rows.append(row)
    except (OSError, UnicodeError, csv.Error) as error:
        report.inconsistencies.append(
            _record_issue("summary_read_error", str(error), path)
        )
        return

    summary_by_key: dict[ExperimentKey, list[dict[str, str]]] = {}
    for row in report.summary_rows:
        key = (row["dataset"], row["model"])
        summary_by_key.setdefault(key, []).append(row)
    for key, rows in summary_by_key.items():
        if len(rows) > 1:
            report.inconsistencies.append(
                _record_issue(
                    "summary_duplicate_combination",
                    f"summary.csv contains {len(rows)} rows for {key!r}",
                    path,
                    key,
                )
            )

    for key, record in report.experiments.items():
        rows = summary_by_key.get(key, [])
        if not rows:
            report.inconsistencies.append(
                _record_issue(
                    "json_missing_from_summary",
                    f"completed JSON record {key!r} has no summary row",
                    path,
                    key,
                )
            )
            continue
        if len(rows) != 1:
            continue
        row = rows[0]
        for name in ("dataset", "task", "model", "selection_metric", "status"):
            if row.get(name) != str(record[name]):
                report.inconsistencies.append(
                    _record_issue(
                        "summary_value_mismatch",
                        f"summary row {row['__line__']} field {name!r}: "
                        f"{row.get(name)!r} != JSON {record[name]!r}",
                        path,
                        key,
                    )
                )
        for name in (
            "best_validation_score",
            "test_score",
            "tuning_duration_seconds",
            "refit_duration_seconds",
            "total_duration_seconds",
        ):
            try:
                value = float(row[name])
            except (TypeError, ValueError):
                value = math.nan
            if not math.isfinite(value) or not math.isclose(
                value,
                float(record[name]),
                rel_tol=1e-9,
                abs_tol=1e-12,
            ):
                report.inconsistencies.append(
                    _record_issue(
                        "summary_value_mismatch",
                        f"summary row {row['__line__']} field {name!r} "
                        f"does not match JSON value {record[name]!r}",
                        path,
                        key,
                    )
                )
        try:
            summary_trial = int(row["best_trial_number"])
        except (TypeError, ValueError):
            summary_trial = None
        if summary_trial != record["best_trial_number"]:
            report.inconsistencies.append(
                _record_issue(
                    "summary_value_mismatch",
                    f"summary row {row['__line__']} best_trial_number "
                    "does not match JSON",
                    path,
                    key,
                )
            )

    for key, rows in summary_by_key.items():
        if key not in report.experiments:
            report.inconsistencies.append(
                _record_issue(
                    "summary_without_json",
                    f"summary row {rows[0]['__line__']} has no valid completed JSON for {key!r}",
                    path,
                    key,
                )
            )


def load_experiment_results(results_dir: str | Path) -> ResultLoadReport:
    """Load completed JSONs and cross-check them against ``summary.csv``.

    Malformed files are retained in the report as issues. They are never
    silently treated as valid results. Files under ``smoke_test_archive`` are
    excluded by discovering only within ``experiments/`` and ``failures/``.
    """
    report = ResultLoadReport(results_dir=Path(results_dir))
    _load_experiments(report)
    _load_failures(report)
    _parse_summary(report)
    return report
