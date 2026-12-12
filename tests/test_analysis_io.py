import csv
import json
import copy

import pytest

from tabular_benchmark.analysis.io import SUMMARY_FIELDS, load_experiment_results


def _experiment(dataset="wine", model="MLP"):
    model_identifier = {
        "FT-Transformer": "ft_transformer",
        "TabNet": "tabnet",
    }.get(model, model)
    config = {"test_parameter": 1}
    is_neural = model in {"MLP", "FT-Transformer", "TabNet"}
    trial = {
        "trial_number": 1,
        "config": config,
        "status": "success",
        "best_epoch": 2 if is_neural else None,
        "best_validation_loss": 0.4 if is_neural else None,
        "epochs_trained": 2 if is_neural else 0,
        "history": (
            {"train_loss": [0.6, 0.4], "val_loss": [0.5, 0.4]}
            if is_neural
            else {}
        ),
        "validation_score": 0.8,
        "error": None,
        "duration_seconds": 4.0,
    }
    tuning = {
        "model_name": model_identifier,
        "task": "classification",
        "trials": [trial],
        "best_trial_number": 1,
        "best_config": config,
        "best_validation_score": 0.8,
        "selection_metric": "accuracy",
        "duration_seconds": 4.0,
    }
    return {
        "status": "completed",
        "dataset": dataset,
        "dataset_name": dataset,
        "task": "classification",
        "model": model,
        "model_name": model_identifier,
        "selection_metric": "accuracy",
        "best_validation_score": 0.8,
        "test_score": 0.75,
        "best_trial_number": 1,
        "best_config": config,
        "tuning_duration_seconds": 4.0,
        "refit_duration_seconds": 1.0,
        "total_duration_seconds": 5.0,
        "dataset_metadata": {
            "openml_id": 1,
            "target_name": "target",
            "n_samples": 100,
            "n_features": 2,
            "feature_names": ["x1", "x2"],
            "feature_types": {"x1": "numeric", "x2": "numeric"},
        },
        "tuning_result": tuning,
    }


def _regression_experiment():
    record = _experiment(dataset="regression", model="GBT")
    record["task"] = "regression"
    record["selection_metric"] = "r2"
    record["best_validation_score"] = -0.5
    record["test_score"] = -1.25
    tuning = record["tuning_result"]
    tuning["task"] = "regression"
    tuning["selection_metric"] = "r2"
    tuning["best_validation_score"] = -0.5
    trial = tuning["trials"][0]
    trial["validation_score"] = -0.5
    trial["best_epoch"] = None
    trial["best_validation_loss"] = None
    trial["epochs_trained"] = 0
    trial["history"] = {}
    return record


def _failure(dataset="isolet", model="FT-Transformer", **updates):
    record = {
        "status": "failed",
        "dataset": dataset,
        "task": "regression",
        "model": model,
        "failed_at": "2026-12-03T03:16:00.222133+00:00",
        "total_duration_seconds": 9189.5889,
        "error": "CUDA out of memory",
    }
    record.update(updates)
    return record


def _summary_row(record):
    return {
        "dataset": record["dataset"],
        "task": record["task"],
        "model": record["model"],
        "selection_metric": record["selection_metric"],
        "best_validation_score": str(record["best_validation_score"]),
        "test_score": str(record["test_score"]),
        "best_trial_number": str(record["best_trial_number"]),
        "tuning_duration_seconds": str(record["tuning_duration_seconds"]),
        "refit_duration_seconds": str(record["refit_duration_seconds"]),
        "total_duration_seconds": str(record["total_duration_seconds"]),
        "status": record["status"],
    }


def _write_summary(results_dir, rows, fields=SUMMARY_FIELDS):
    with (results_dir / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_experiment(results_dir, record, filename=None):
    path = results_dir / "experiments" / record["dataset"] / (filename or f"{record['model']}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record), encoding="utf-8")
    return path


def _write_failure(results_dir, record, dataset_dir=None, filename=None):
    path = results_dir / "failures" / (dataset_dir or record["dataset"]) / (filename or f"{record['model']}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record), encoding="utf-8")
    return path


def test_loads_valid_json_and_cross_checks_summary(tmp_path):
    record = _experiment()
    _write_experiment(tmp_path, record)
    _write_summary(tmp_path, [_summary_row(record)])

    report = load_experiment_results(tmp_path)

    assert report.experiments[("wine", "MLP")] == record
    assert report.is_consistent
    assert report.issues == []


def test_reports_malformed_json_instead_of_skipping_it(tmp_path):
    path = tmp_path / "experiments" / "wine" / "MLP.json"
    path.parent.mkdir(parents=True)
    path.write_text("{broken", encoding="utf-8")
    _write_summary(tmp_path, [])

    report = load_experiment_results(tmp_path)

    assert len(report.malformed_experiments) == 1
    assert report.malformed_experiments[0].code == "malformed_json"
    assert report.malformed_experiments[0].key == ("wine", "MLP")


def test_reports_missing_fields_and_bad_trial_types(tmp_path):
    record = _experiment()
    del record["test_score"]
    record["tuning_result"]["trials"][0]["duration_seconds"] = "4s"
    _write_experiment(tmp_path, record)
    _write_summary(tmp_path, [])

    report = load_experiment_results(tmp_path)

    issue = report.malformed_experiments[0]
    assert issue.code == "invalid_experiment"
    assert "test_score" in issue.message
    assert "duration_seconds must be finite" in issue.message
    assert ("wine", "MLP") not in report.experiments


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("trial_number", 0, "trial_number must be a positive integer"),
        ("status", "skipped", "status must be 'success' or 'failed'"),
        ("validation_score", 1.2, "validation_score accuracy must be between 0 and 1"),
        ("duration_seconds", -1.0, "duration_seconds must be finite and non-negative"),
        ("epochs_trained", -1, "epochs_trained must be a non-negative integer"),
        ("best_epoch", "two", "best_epoch must be null or a positive integer"),
        ("history", {"train_loss": "bad", "val_loss": [0.4]}, "history.train_loss must be a list"),
    ],
)
def test_trial_schema_fields_are_validated(tmp_path, field, value, message):
    record = _experiment()
    record["tuning_result"]["trials"][0][field] = value
    _write_experiment(tmp_path, record)
    _write_summary(tmp_path, [])

    report = load_experiment_results(tmp_path)

    assert message in report.malformed_experiments[0].message


def test_accepts_tree_trials_and_failed_trial_schema_variants(tmp_path):
    record = _experiment(dataset="tree", model="XGBoost")
    failed_trial = {
        "trial_number": 2,
        "config": {},
        "status": "failed",
        "best_epoch": None,
        "best_validation_loss": None,
        "epochs_trained": 0,
        "history": {},
        "validation_score": None,
        "error": "failed config",
        "duration_seconds": 0.2,
    }
    record["tuning_result"]["trials"].append(failed_trial)
    _write_experiment(tmp_path, record)
    _write_summary(tmp_path, [_summary_row(record)])

    report = load_experiment_results(tmp_path)

    assert ("tree", "XGBoost") in report.experiments
    assert report.malformed_experiments == []


def test_classification_accuracy_is_bounded(tmp_path):
    record = _experiment()
    record["test_score"] = 1.01
    _write_experiment(tmp_path, record)
    _write_summary(tmp_path, [])

    report = load_experiment_results(tmp_path)

    assert "test_score accuracy must be between 0 and 1" in report.malformed_experiments[0].message


def test_negative_regression_r2_is_valid(tmp_path):
    record = _regression_experiment()
    _write_experiment(tmp_path, record)
    _write_summary(tmp_path, [_summary_row(record)])

    report = load_experiment_results(tmp_path)

    assert report.experiments[("regression", "GBT")]["test_score"] == -1.25
    assert report.is_consistent


def test_detects_duplicate_completed_json_claims(tmp_path):
    record = _experiment()
    _write_experiment(tmp_path, record)
    # This file declares the same key but is misplaced by filename.
    _write_experiment(tmp_path, record, filename="copy.json")
    _write_summary(tmp_path, [_summary_row(record)])

    report = load_experiment_results(tmp_path)

    assert report.duplicate_experiments[("wine", "MLP")]
    assert ("wine", "MLP") not in report.experiments
    assert any(issue.code == "experiment_path_mismatch" for issue in report.issues)


def test_failure_path_mismatch_is_quarantined_under_path_key(tmp_path):
    record = _failure(dataset="superconduct")
    path = _write_failure(tmp_path, record, dataset_dir="isolet")
    _write_summary(tmp_path, [])

    report = load_experiment_results(tmp_path)

    assert not report.failures
    mismatch = next(issue for issue in report.issues if issue.code == "failure_path_mismatch")
    assert mismatch.key == ("isolet", "FT-Transformer")
    assert "('superconduct', 'FT-Transformer')" in mismatch.message
    assert str(path) == mismatch.source


def test_duplicate_failure_claims_are_preserved(tmp_path):
    record = _failure()
    _write_failure(tmp_path, record)
    _write_failure(tmp_path, record, filename="copy.json")
    _write_summary(tmp_path, [])

    report = load_experiment_results(tmp_path)

    assert report.duplicate_failures[("isolet", "FT-Transformer")]
    assert ("isolet", "FT-Transformer") not in report.failures
    assert any(issue.code == "duplicate_failure" for issue in report.issues)


def test_validates_failure_timestamp_and_duration_when_present(tmp_path):
    record = _failure(failed_at="not-a-date", total_duration_seconds=-2)
    _write_failure(tmp_path, record)
    _write_summary(tmp_path, [])

    report = load_experiment_results(tmp_path)

    issue = report.malformed_failures[0]
    assert "valid ISO-8601 timestamp" in issue.message
    assert "finite and non-negative" in issue.message
    assert not report.failures


def test_reports_summary_value_mismatch(tmp_path):
    record = _experiment()
    _write_experiment(tmp_path, record)
    row = _summary_row(record)
    row["test_score"] = "0.99"
    _write_summary(tmp_path, [row])

    report = load_experiment_results(tmp_path)

    assert report.experiments[("wine", "MLP")]["test_score"] == 0.75
    mismatch = [issue for issue in report.inconsistencies if issue.code == "summary_value_mismatch"]
    assert len(mismatch) == 1
    assert mismatch[0].key == ("wine", "MLP")


def test_reports_duplicate_summary_rows(tmp_path):
    record = _experiment()
    _write_experiment(tmp_path, record)
    _write_summary(tmp_path, [_summary_row(record), _summary_row(record)])

    report = load_experiment_results(tmp_path)

    issue = next(issue for issue in report.inconsistencies if issue.code == "summary_duplicate_combination")
    assert issue.key == ("wine", "MLP")


def test_reports_json_missing_from_summary(tmp_path):
    record = _experiment()
    _write_experiment(tmp_path, record)
    _write_summary(tmp_path, [])

    report = load_experiment_results(tmp_path)

    issue = next(issue for issue in report.inconsistencies if issue.code == "json_missing_from_summary")
    assert issue.key == ("wine", "MLP")


def test_reports_summary_row_without_json(tmp_path):
    record = _experiment()
    _write_summary(tmp_path, [_summary_row(record)])

    report = load_experiment_results(tmp_path)

    issue = next(issue for issue in report.inconsistencies if issue.code == "summary_without_json")
    assert issue.key == ("wine", "MLP")


def test_reports_malformed_summary_schema_and_short_rows(tmp_path):
    _write_summary(tmp_path, [], fields=("dataset", "model"))
    report = load_experiment_results(tmp_path)
    assert any(issue.code == "summary_missing_columns" for issue in report.issues)

    path = tmp_path / "summary.csv"
    path.write_text(",".join(SUMMARY_FIELDS) + "\nwine,classification\n", encoding="utf-8")
    report = load_experiment_results(tmp_path)
    assert any(issue.code == "summary_malformed_row" for issue in report.issues)


def test_reports_unexpected_files_without_treating_them_as_results(tmp_path):
    unexpected = tmp_path / "experiments" / "wine" / "notes.txt"
    unexpected.parent.mkdir(parents=True)
    unexpected.write_text("not a result", encoding="utf-8")
    _write_summary(tmp_path, [])

    report = load_experiment_results(tmp_path)

    assert not report.experiments
    assert any(issue.source == str(unexpected) for issue in report.unexpected_files)


def test_excludes_smoke_test_archive(tmp_path):
    record = _experiment()
    _write_experiment(tmp_path, record)
    smoke = tmp_path / "smoke_test_archive" / "wine" / "MLP.json"
    smoke.parent.mkdir(parents=True)
    smoke.write_text("not even valid JSON", encoding="utf-8")
    _write_summary(tmp_path, [_summary_row(record)])

    report = load_experiment_results(tmp_path)

    assert list(report.experiments) == [("wine", "MLP")]
    assert report.malformed_experiments == []
