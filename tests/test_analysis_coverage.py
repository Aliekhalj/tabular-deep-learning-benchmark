import csv
import json

from tabular_benchmark.analysis.coverage import build_coverage_report
from tabular_benchmark.analysis.io import SUMMARY_FIELDS


MODELS = ("RandomForest", "GBT", "XGBoost", "MLP", "FT-Transformer", "TabNet")


def _experiment(dataset="toy", model="MLP"):
    model_identifier = {"FT-Transformer": "ft_transformer", "TabNet": "tabnet"}.get(model, model)
    config = {}
    trial = {
        "trial_number": 1,
        "config": config,
        "status": "success",
        "best_epoch": 1,
        "best_validation_loss": 0.3,
        "epochs_trained": 1,
        "history": {"train_loss": [0.4], "val_loss": [0.3]},
        "validation_score": 0.8,
        "error": None,
        "duration_seconds": 1.0,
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
        "tuning_duration_seconds": 1.0,
        "refit_duration_seconds": 1.0,
        "total_duration_seconds": 2.0,
        "dataset_metadata": {
            "openml_id": 1,
            "target_name": "target",
            "n_samples": 100,
            "n_features": 1,
            "feature_names": ["x"],
            "feature_types": {"x": "numeric"},
        },
        "tuning_result": {
            "model_name": model_identifier,
            "task": "classification",
            "trials": [trial],
            "best_trial_number": 1,
            "best_config": config,
            "best_validation_score": 0.8,
            "selection_metric": "accuracy",
            "duration_seconds": 1.0,
        },
    }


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


def _write_summary(results_dir, rows=()):
    results_dir.mkdir(parents=True, exist_ok=True)
    with (results_dir / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _write_experiment(results_dir, record, filename=None):
    path = results_dir / "experiments" / record["dataset"] / (filename or f"{record['model']}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record), encoding="utf-8")
    return path


def _write_failure(results_dir, dataset="isolet", model="FT-Transformer", **updates):
    record = {
        "status": "failed",
        "dataset": dataset,
        "task": "regression",
        "model": model,
        "failed_at": "2026-12-03T03:16:00.222133+00:00",
        "total_duration_seconds": 9189.5,
        "error": "CUDA out of memory",
    }
    record.update(updates)
    path = results_dir / "failures" / dataset / f"{model}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record), encoding="utf-8")
    return path


def _outage_evidence(project):
    docs = project / "docs" / "decisions.md"
    docs.parent.mkdir(parents=True, exist_ok=True)
    docs.write_text(
        "The superconduct FT-Transformer run was interrupted by a power outage. "
        "It did not produce a completed result file.",
        encoding="utf-8",
    )
    log = project / "logs" / "benchmark.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(
        "Running: superconduct / FT-Transformer\n"
        "Dataset: superconduct | Model: ft_transformer | Trial: 47/50 | Status: success\n",
        encoding="utf-8",
    )
    return docs, log


def test_isolet_cuda_oom_is_classified_as_failed(tmp_path):
    results = tmp_path / "results"
    _write_summary(results)
    _write_failure(results)

    report = build_coverage_report(results, datasets=("isolet",), models=MODELS)

    entry = report.get("isolet", "FT-Transformer")
    assert entry.status == "failed"
    assert "CUDA out-of-memory" in entry.reason
    assert report.counts["failed"] == 1


def test_superconduct_interruption_has_visible_supporting_evidence(tmp_path):
    results = tmp_path / "results"
    _write_summary(results)
    docs, log = _outage_evidence(tmp_path)

    report = build_coverage_report(results, datasets=("superconduct",), models=MODELS)

    entry = report.get("superconduct", "FT-Transformer")
    assert entry.status == "interrupted"
    assert str(docs) in entry.evidence
    assert str(log) in entry.evidence
    assert str(log) in report.format_summary()
    assert any(
        row["model"] == "FT-Transformer" and str(docs) in row["evidence"]
        for row in report.to_dict()["entries"]
    )


def test_absent_run_without_interruption_evidence_is_missing(tmp_path):
    results = tmp_path / "results"
    _write_summary(results)

    report = build_coverage_report(results, datasets=("toy",), models=("MLP",))

    assert report.get("toy", "MLP").status == "missing"
    assert report.counts["missing"] == 1


def test_invalid_experiment_is_artifact_problem(tmp_path):
    results = tmp_path / "results"
    _write_summary(results)
    path = results / "experiments" / "toy" / "MLP.json"
    path.parent.mkdir(parents=True)
    path.write_text('{"status":"completed"}', encoding="utf-8")

    report = build_coverage_report(results, datasets=("toy",), models=("MLP",))

    assert report.get("toy", "MLP").status == "artifact_problem"


def test_duplicate_completed_records_are_artifact_problem(tmp_path):
    results = tmp_path / "results"
    _write_summary(results)
    record = _experiment()
    _write_experiment(results, record)
    _write_experiment(results, record, filename="copy.json")

    report = build_coverage_report(results, datasets=("toy",), models=("MLP",))

    entry = report.get("toy", "MLP")
    assert entry.status == "artifact_problem"
    assert "duplicate_completed_records" in entry.problem_codes


def test_duplicate_failure_records_are_artifact_problem(tmp_path):
    results = tmp_path / "results"
    _write_summary(results)
    _write_failure(results)
    duplicate = results / "failures" / "isolet" / "copy.json"
    duplicate.write_text(
        json.dumps(
            {
                "status": "failed",
                "dataset": "isolet",
                "task": "regression",
                "model": "FT-Transformer",
                "error": "second failure claim",
            }
        ),
        encoding="utf-8",
    )

    report = build_coverage_report(results, datasets=("isolet",), models=("FT-Transformer",))

    entry = report.get("isolet", "FT-Transformer")
    assert entry.status == "artifact_problem"
    assert "duplicate_failure_records" in entry.problem_codes
    assert len(entry.evidence) >= 2


def test_completed_plus_failed_evidence_is_artifact_problem(tmp_path):
    results = tmp_path / "results"
    record = _experiment(dataset="isolet", model="FT-Transformer")
    _write_experiment(results, record)
    _write_failure(results)
    _write_summary(results, [_summary_row(record)])

    report = build_coverage_report(results, datasets=("isolet",), models=("FT-Transformer",))

    entry = report.get("isolet", "FT-Transformer")
    assert entry.status == "artifact_problem"
    assert "completed_and_failed_evidence" in entry.problem_codes
    assert len(entry.evidence) >= 2


def test_valid_failure_plus_malformed_artifact_is_artifact_problem(tmp_path):
    results = tmp_path / "results"
    _write_summary(results)
    _write_failure(results)
    malformed = results / "experiments" / "isolet" / "FT-Transformer.json"
    malformed.parent.mkdir(parents=True)
    malformed.write_text("{broken", encoding="utf-8")

    report = build_coverage_report(results, datasets=("isolet",), models=("FT-Transformer",))

    entry = report.get("isolet", "FT-Transformer")
    assert entry.status == "artifact_problem"
    assert "malformed_json" in entry.problem_codes


def test_misplaced_failure_is_not_assigned_to_declared_content_key(tmp_path):
    results = tmp_path / "results"
    _write_summary(results)
    misplaced = results / "failures" / "isolet" / "FT-Transformer.json"
    misplaced.parent.mkdir(parents=True, exist_ok=True)
    misplaced.write_text(
        json.dumps(
            {
                "status": "failed",
                "dataset": "superconduct",
                "task": "regression",
                "model": "FT-Transformer",
                "error": "misplaced record",
            }
        ),
        encoding="utf-8",
    )

    report = build_coverage_report(
        results,
        datasets=("isolet", "superconduct"),
        models=("FT-Transformer",),
    )

    assert report.get("isolet", "FT-Transformer").status == "artifact_problem"
    assert report.get("superconduct", "FT-Transformer").status == "missing"


def test_summary_mismatch_makes_json_slot_artifact_problem(tmp_path):
    results = tmp_path / "results"
    record = _experiment()
    _write_experiment(results, record)
    row = _summary_row(record)
    row["test_score"] = "0.99"
    _write_summary(results, [row])

    report = build_coverage_report(results, datasets=("toy",), models=("MLP",))

    assert report.get("toy", "MLP").status == "artifact_problem"
    assert "summary_value_mismatch" in report.get("toy", "MLP").problem_codes


def test_failure_plus_interruption_evidence_is_artifact_problem(tmp_path):
    results = tmp_path / "results"
    _write_summary(results)
    _write_failure(results, dataset="superconduct")
    _outage_evidence(tmp_path)

    report = build_coverage_report(
        results,
        datasets=("superconduct",),
        models=("FT-Transformer",),
    )

    entry = report.get("superconduct", "FT-Transformer")
    assert entry.status == "artifact_problem"
    assert "failure_and_interruption_evidence" in entry.problem_codes


def test_unexpected_file_is_global_diagnostic_not_a_result(tmp_path):
    results = tmp_path / "results"
    record = _experiment()
    _write_experiment(results, record)
    _write_summary(results, [_summary_row(record)])
    note = results / "experiments" / "toy" / "notes.txt"
    note.write_text("not a result", encoding="utf-8")

    report = build_coverage_report(results, datasets=("toy",), models=("MLP",))

    assert report.get("toy", "MLP").status == "completed"
    assert any(issue.code == "unexpected_experiment_file" for issue in report.diagnostics)
