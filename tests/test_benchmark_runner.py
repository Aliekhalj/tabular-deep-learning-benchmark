import csv
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from tabular_benchmark.experiments import benchmark


@dataclass
class FakeExperimentResult:
    dataset_name: str = "toy"
    model_name: str = "RandomForest"
    task: str = "classification"
    selection_metric: str = "accuracy"
    best_validation_score: float = 0.85
    test_score: float = 0.82
    best_trial_number: int = 3
    tuning_duration_seconds: float = 1.25
    refit_duration_seconds: float = 2.50


@pytest.fixture
def benchmark_setup(tmp_path, monkeypatch):
    """Provide mocked configuration, dataset, and experiment dependencies."""

    configs = {
        "benchmark.toml": {
            "benchmark": {"master_seed": 42},
            "split": {},
            "tuning": {},
            "training": {},
            "data": {},
        },
        "datasets.toml": {
            "datasets": {
                "toy": {"task": "classification"},
            },
        },
        "ft_transformer.toml": {},
        "tabnet.toml": {},
    }

    def fake_load_toml(path):
        return configs[Path(path).name]

    dataset = SimpleNamespace(
        openml_id=123,
        target_name="target",
        X=pd.DataFrame({"feature": [1, 2, 3]}),
        feature_names=["feature"],
        feature_types=["numerical"],
    )

    monkeypatch.setattr(benchmark, "load_toml", fake_load_toml)
    monkeypatch.setattr(
        benchmark,
        "load_openml_dataset",
        Mock(return_value=dataset),
    )

    return tmp_path, dataset


def test_successful_experiment_persists_timing(
    benchmark_setup,
    monkeypatch,
):
    results_dir, _ = benchmark_setup

    result = FakeExperimentResult()
    monkeypatch.setattr(
        benchmark,
        "run_single_experiment",
        Mock(return_value=result),
    )

    benchmark.run_benchmark(
        dataset_names=["toy"],
        model_names=["RandomForest"],
        results_dir=results_dir,
        device="cpu",
    )

    result_path = (
        results_dir
        / "experiments"
        / "toy"
        / "RandomForest.json"
    )

    assert result_path.exists()

    with result_path.open(encoding="utf-8") as file:
        record = json.load(file)

    assert record["status"] == "completed"
    assert record["status"] == "completed"
    assert record["tuning_duration_seconds"] == 1.25
    assert record["refit_duration_seconds"] == 2.50
    assert record["total_duration_seconds"] >= 0

    summary_path = results_dir / "summary.csv"

    assert summary_path.exists()

    with summary_path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 1

    row = rows[0]
    assert row["dataset"] == "toy"
    assert row["model"] == "RandomForest"
    assert float(row["tuning_duration_seconds"]) == 1.25
    assert float(row["refit_duration_seconds"]) == 2.50
    assert float(row["total_duration_seconds"]) >= 0


def test_failed_experiment_persists_total_duration(
    benchmark_setup,
    monkeypatch,
):
    results_dir, _ = benchmark_setup

    monkeypatch.setattr(
        benchmark,
        "run_single_experiment",
        Mock(side_effect=RuntimeError("Training failed")),
    )

    benchmark.run_benchmark(
        dataset_names=["toy"],
        model_names=["RandomForest"],
        results_dir=results_dir,
        device="cpu",
    )

    failure_path = (
        results_dir
        / "failures"
        / "toy"
        / "RandomForest.json"
    )

    assert failure_path.exists()

    with failure_path.open(encoding="utf-8") as file:
        record = json.load(file)

    assert record["status"] == "completed"
    assert record["status"] == "failed"
    assert record["dataset"] == "toy"
    assert record["model"] == "RandomForest"
    assert "Training failed" in record["error"]
    assert record["total_duration_seconds"] >= 0

    # Failed experiments must not appear in the successful summary.
    summary_path = results_dir / "summary.csv"

    with summary_path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    assert rows == []


def test_successful_retry_removes_stale_failure_record(
    benchmark_setup,
    monkeypatch,
):
    results_dir, _ = benchmark_setup

    failure_path = (
        results_dir
        / "failures"
        / "toy"
        / "RandomForest.json"
    )
    failure_path.parent.mkdir(parents=True)
    failure_path.write_text(
        json.dumps({"status": "failed", "error": "Previous failure"}),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        benchmark,
        "run_single_experiment",
        Mock(return_value=FakeExperimentResult()),
    )

    benchmark.run_benchmark(
        dataset_names=["toy"],
        model_names=["RandomForest"],
        results_dir=results_dir,
        device="cpu",
    )

    result_path = (
        results_dir
        / "experiments"
        / "toy"
        / "RandomForest.json"
    )

    assert result_path.exists()
    assert not failure_path.exists()

    with result_path.open(encoding="utf-8") as file:
        record = json.load(file)

    assert record["status"] == "completed"

def test_resume_skips_only_valid_completed_result(benchmark_setup, monkeypatch):
    results_dir, _ = benchmark_setup
    result_path = results_dir / "experiments" / "toy" / "RandomForest.json"
    result_path.parent.mkdir(parents=True)
    result_path.write_text(
        json.dumps({
            "status": "completed", "dataset": "toy", "model": "RandomForest",
            "task": "classification", "test_score": 0.82,
            "selection_metric": "accuracy", "best_validation_score": 0.85,
            "best_trial_number": 3,
        }),
        encoding="utf-8",
    )
    run = Mock(side_effect=AssertionError("valid completion must be skipped"))
    monkeypatch.setattr(benchmark, "run_single_experiment", run)

    benchmark.run_benchmark(
        dataset_names=["toy"], model_names=["RandomForest"],
        results_dir=results_dir, device="cpu",
    )

    run.assert_not_called()
    assert json.loads(result_path.read_text(encoding="utf-8"))["test_score"] == 0.82


@pytest.mark.parametrize("record", [
    {"status": "failed", "dataset": "toy", "model": "RandomForest", "task": "classification", "test_score": 0.82},
    {"status": "completed", "dataset": "other", "model": "RandomForest", "task": "classification", "test_score": 0.82},
    {"status": "completed", "dataset": "toy", "model": "RandomForest", "task": "classification", "test_score": float("nan")},
    {"status": "completed", "dataset": "toy", "model": "RandomForest", "task": "classification", "test_score": 0.82, "best_validation_score": 0.85, "best_trial_number": 3},
])
def test_resume_rejects_invalid_existing_result_without_overwrite(benchmark_setup, monkeypatch, record):
    results_dir, _ = benchmark_setup
    result_path = results_dir / "experiments" / "toy" / "RandomForest.json"
    result_path.parent.mkdir(parents=True)
    # JSON NaN is accepted by Python's encoder but must fail finite-score validation.
    result_path.write_text(json.dumps(record), encoding="utf-8")
    before = result_path.read_bytes()
    run = Mock(side_effect=AssertionError("invalid result must not trigger implicit rerun"))
    monkeypatch.setattr(benchmark, "run_single_experiment", run)

    with pytest.raises(ValueError, match="Existing"):
        benchmark.run_benchmark(
            dataset_names=["toy"], model_names=["RandomForest"],
            results_dir=results_dir, device="cpu",
        )

    run.assert_not_called()
    assert result_path.read_bytes() == before
