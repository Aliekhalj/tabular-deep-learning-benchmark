import csv
import json

from tabular_benchmark.analysis.phase3 import build_phase3_analysis, write_phase3_analysis
from tabular_benchmark.experiments.phase3 import enumerate_fits


def _records_for_one_dataset_model(dataset="fifa", model="RandomForest"):
    fits, _ = enumerate_fits()
    selected = [fit for fit in fits if fit.dataset == dataset and fit.model == model]
    records = {}
    for fit in selected:
        if fit.experiment == "noise":
            score = (0.50 + fit.model_seed / 1000) if fit.condition == "baseline" else (
                0.45 + fit.level / 1000 + fit.model_seed / 10000
            )
        elif fit.condition == "ordinary_baseline":
            score = 0.60 + fit.model_seed / 10000
        elif fit.condition == "gaussianized_baseline":
            score = 0.55 + fit.model_seed / 10000
        else:
            score = 0.52 + fit.rotation_seed / 1000 + fit.model_seed / 10000
        records[fit.fit_id] = {"score": score, "metric": "r2"}
    return records


def test_noise_paired_differences_use_matching_seed_baseline():
    records = _records_for_one_dataset_model()
    analysis = build_phase3_analysis(records)
    row = next(
        row for row in analysis["noise_per_dataset"]
        if row["dataset"] == "fifa" and row["noise_features"] == 5
    )
    pairs = json.loads(row["paired_differences_by_seed_json"])
    assert row["n"] == row["n_paired"] == 5
    assert all(pair["difference"] < 0 for pair in pairs)
    assert row["mean_paired_difference"] == sum(p["difference"] for p in pairs) / 5


def test_rotation_summarizes_seeds_then_rotations_and_preprocessing_separately():
    records = _records_for_one_dataset_model()
    analysis = build_phase3_analysis(records)
    rotations = [r for r in analysis["rotation_per_rotation"] if r["dataset"] == "fifa"]
    summary = next(r for r in analysis["rotation_per_dataset"] if r["dataset"] == "fifa")
    preprocessing = next(r for r in analysis["preprocessing_per_dataset"] if r["dataset"] == "fifa")
    assert len(rotations) == 10
    assert all(r["n_model_seeds"] == 3 for r in rotations)
    assert summary["rotation_count"] == summary["n_paired_rotations"] == 10
    assert summary["mean_paired_difference_vs_gaussianized"] < 0
    assert preprocessing["mean_preprocessing_difference"] < 0
    assert preprocessing["n_model_seeds"] == 3


def test_output_writer_creates_machine_readable_tables(tmp_path):
    paths = write_phase3_analysis(build_phase3_analysis(_records_for_one_dataset_model()), tmp_path)
    assert {path.name for path in paths} == {
        "noise_per_dataset.csv",
        "rotation_per_rotation.csv",
        "rotation_per_dataset.csv",
        "preprocessing_per_dataset.csv",
        "methodology.md",
    }
    with (tmp_path / "noise_per_dataset.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 4
    assert {row["model"] for row in rows} == {"RandomForest"}
