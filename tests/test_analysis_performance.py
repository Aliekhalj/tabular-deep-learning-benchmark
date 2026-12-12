import csv
import json

from tabular_benchmark.analysis.coverage import DEFAULT_MODELS
from tabular_benchmark.analysis.io import load_experiment_results
from tabular_benchmark.analysis.performance import (
    build_performance_analysis,
    write_performance_outputs,
    _rank_scores,
)


def _record(dataset, model, task, score):
    identifier = {"FT-Transformer": "ft_transformer", "TabNet": "tabnet"}.get(model, model)
    neural = model in {"MLP", "FT-Transformer", "TabNet"}
    config = {"width": 8}
    trial = {
        "trial_number": 1,
        "config": config,
        "status": "success",
        "best_epoch": 1 if neural else None,
        "best_validation_loss": 0.1 if neural else None,
        "epochs_trained": 1 if neural else 0,
        "history": {"train_loss": [0.2], "val_loss": [0.1]} if neural else {},
        "validation_score": score * 0.6,
        "error": None,
        "duration_seconds": 1.0,
    }
    return {
        "status": "completed",
        "dataset": dataset,
        "dataset_name": dataset,
        "task": task,
        "model": model,
        "model_name": identifier,
        "selection_metric": "accuracy" if task == "classification" else "r2",
        "best_validation_score": score * 0.8,
        "test_score": score,
        "best_trial_number": 1,
        "best_config": config,
        "tuning_duration_seconds": 1.0,
        "refit_duration_seconds": 1.0,
        "total_duration_seconds": 2.0,
        "dataset_metadata": {
            "openml_id": 1,
            "target_name": "target",
            "n_samples": 10,
            "n_features": 1,
            "feature_names": ["x"],
            "feature_types": {"x": "numeric"},
        },
        "tuning_result": {
            "model_name": identifier,
            "task": task,
            "trials": [trial],
            "best_trial_number": 1,
            "best_config": config,
            "best_validation_score": score * 0.8,
            "selection_metric": "accuracy" if task == "classification" else "r2",
            "duration_seconds": 1.0,
        },
    }


def _write_record(root, record, *, archive=False):
    base = root / "results"
    if archive:
        path = base / "smoke_test_archive" / record["dataset"] / f"{record['model']}.json"
    else:
        path = base / "experiments" / record["dataset"] / f"{record['model']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record), encoding="utf-8")
    return path


def _write_config(root, datasets):
    lines = []
    for dataset, task in datasets.items():
        lines += [f"[datasets.{dataset}]", f'task = "{task}"', ""]
    path = root / "configs" / "datasets.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def test_average_rank_under_exact_ties():
    assert _rank_scores({"a": 0.9, "b": 0.9, "c": 0.4, "d": 0.2}, ("a", "b", "c", "d")) == {
        "a": 1.5,
        "b": 1.5,
        "c": 3.0,
        "d": 4.0,
    }


def test_win_tie_loss_counts_compare_each_pair_per_dataset():
    records = {
        ("d1", "a"): {"test_score": 0.9},
        ("d1", "b"): {"test_score": 0.9},
        ("d1", "c"): {"test_score": 0.2},
    }
    from tabular_benchmark.analysis.performance import _make_comparison

    result = _make_comparison(
        name="test", task="classification", datasets=("d1",), models=("a", "b", "c"), experiments=records
    )
    summary = {row["model"]: row for row in result.model_summary}
    assert (summary["a"]["wins"], summary["a"]["ties"], summary["a"]["losses"]) == (1, 1, 0)
    assert (summary["c"]["wins"], summary["c"]["ties"], summary["c"]["losses"]) == (0, 0, 2)
    assert summary["a"]["datasets_included"] == 1


def test_metric_selection_and_missing_ft_regression_cases(tmp_path):
    _write_config(tmp_path, {"class_data": "classification", "reg_a": "regression", "reg_b": "regression"})
    results = tmp_path / "results"
    for model in DEFAULT_MODELS:
        _write_record(tmp_path, _record("class_data", model, "classification", 0.8))
    five = tuple(model for model in DEFAULT_MODELS if model != "FT-Transformer")
    for dataset in ("reg_a", "reg_b"):
        for model in five:
            _write_record(tmp_path, _record(dataset, model, "regression", -0.5))
    report = load_experiment_results(results)
    analysis = build_performance_analysis(
        report,
        datasets_by_task={"classification": ("class_data",), "regression": ("reg_a", "reg_b")},
    )

    assert analysis.comparisons["classification"].metric == "accuracy"
    assert analysis.comparisons["regression_sensitivity"].metric == "r2"
    assert analysis.comparisons["regression_primary"].datasets == ()
    assert analysis.comparisons["regression_sensitivity"].datasets == ("reg_a", "reg_b")
    assert {row["dataset"] for row in analysis.incomplete_regression_ft} == {"reg_a", "reg_b"}


def test_performance_uses_test_scores_not_validation_scores(tmp_path):
    _write_config(tmp_path, {"d": "classification"})
    expected = {}
    for index, model in enumerate(DEFAULT_MODELS):
        score = 0.81 + index / 100
        expected[model] = score
        _write_record(tmp_path, _record("d", model, "classification", score))
    report = load_experiment_results(tmp_path / "results")
    analysis = build_performance_analysis(
        report, datasets_by_task={"classification": ("d",), "regression": ()}
    )
    row = analysis.comparisons["classification"].per_dataset[0]
    assert {model: row[model] for model in DEFAULT_MODELS} == expected
    assert all(
        len(
            {
                report.experiments[("d", model)]["test_score"],
                report.experiments[("d", model)]["best_validation_score"],
                report.experiments[("d", model)]["tuning_result"]["trials"][0]["validation_score"],
            }
        )
        == 3
        for model in DEFAULT_MODELS
    )


def test_full_precision_scores_are_preserved_in_csv(tmp_path):
    _write_config(tmp_path, {"d": "classification"})
    for model, score in zip(DEFAULT_MODELS, (0.12345678901234566, 0.2, 0.3, 0.4, 0.5, 0.6)):
        _write_record(tmp_path, _record("d", model, "classification", score))
    report = load_experiment_results(tmp_path / "results")
    analysis = build_performance_analysis(
        report, datasets_by_task={"classification": ("d",), "regression": ()}
    )
    paths = write_performance_outputs(analysis, tmp_path / "output")
    score_table = next(path for path in paths if path.name == "classification_per_dataset.csv")
    with score_table.open(encoding="utf-8", newline="") as file:
        row = next(csv.DictReader(file))
    assert float(row["RandomForest"]) == 0.12345678901234566


def test_smoke_test_archive_is_excluded_from_scores(tmp_path):
    _write_config(tmp_path, {"d": "classification"})
    for model in DEFAULT_MODELS:
        _write_record(tmp_path, _record("d", model, "classification", 0.5))
    _write_record(tmp_path, _record("d", "MLP", "classification", 1.0), archive=True)
    report = load_experiment_results(tmp_path / "results")
    assert len(report.experiments) == 6
    analysis = build_performance_analysis(
        report, datasets_by_task={"classification": ("d",), "regression": ()}
    )
    mlp = next(row for row in analysis.comparisons["classification"].per_dataset if row["dataset"] == "d")
    assert mlp["MLP"] == 0.5


def test_tied_scores_produce_average_ranks_and_tie_counts():
    from tabular_benchmark.analysis.performance import _make_comparison

    result = _make_comparison(
        name="test",
        task="regression",
        datasets=("d",),
        models=("a", "b"),
        experiments={("d", "a"): {"test_score": -1.0}, ("d", "b"): {"test_score": -1.0}},
    )
    assert [row["rank"] for row in result.rankings] == [1.5, 1.5]
    assert [row["ties"] for row in result.model_summary] == [1, 1]
