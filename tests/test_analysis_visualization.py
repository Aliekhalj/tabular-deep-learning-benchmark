import csv
import hashlib
import itertools
import statistics

from tabular_benchmark.analysis.visualization import (
    COHORT_SPECS,
    MODEL_ORDER,
    generate_visualizations,
    load_visualization_data,
    plot_performance_heatmap,
    plot_pairwise_effects,
)


RANK_FIELDS = (
    "cohort", "scope", "task", "metric", "model", "datasets", "observed_mean_rank",
    "mean_rank_ci95_lower", "mean_rank_ci95_upper", "bootstrap_mean_rank_std_ddof0",
    "bootstrap_replicates", "random_seed",
)
EFFECT_FIELDS = (
    "cohort", "scope", "task", "metric", "difference_units", "model_a", "model_b", "datasets",
    "model_a_wins", "model_b_wins", "exact_ties", "mean_paired_difference_a_minus_b",
    "mean_difference_ci95_lower", "mean_difference_ci95_upper",
    "median_paired_difference_a_minus_b", "median_difference_ci95_lower",
    "median_difference_ci95_upper", "matched_pairs_rank_biserial_a_minus_b",
    "rank_biserial_nonzero_pairs", "bootstrap_replicates", "random_seed",
)


def _write_rows(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _make_inputs(root):
    descriptive = root / "analysis_descriptive"
    effects = root / "analysis_effect_sizes"
    for cohort_index, (cohort, spec) in enumerate(COHORT_SPECS.items()):
        if cohort == "classification":
            datasets = tuple(f"class_{i:02}" for i in range(spec["datasets"]))
        elif cohort == "regression_primary":
            datasets = ("Ailerons", *(f"reg_{i:02}" for i in range(spec["datasets"] - 1)))
        else:
            datasets = ("Ailerons", *(f"reg_{i:02}" for i in range(9)), "isolet", "superconduct")
        models = spec["models"]
        performance_rows = []
        for dataset_index, dataset in enumerate(datasets):
            row = {"dataset": dataset}
            for model in models:
                model_index = MODEL_ORDER.index(model)
                if dataset == "Ailerons" and model == "TabNet":
                    score = -54.549779
                elif spec["task"] == "classification":
                    score = 0.62 + 0.035 * model_index + 0.0001 * dataset_index
                else:
                    score = 0.45 + 0.04 * model_index + 0.0001 * dataset_index
                row[model] = score
            performance_rows.append(row)
        _write_rows(
            descriptive / spec["performance"],
            ("dataset", *models),
            performance_rows,
        )

        rank_rows = []
        for rank, model in enumerate(models, start=1):
            rank_rows.append(
                {
                    "cohort": cohort,
                    "scope": spec["scope"],
                    "task": spec["task"],
                    "metric": spec["metric"],
                    "model": model,
                    "datasets": spec["datasets"],
                    "observed_mean_rank": rank,
                    "mean_rank_ci95_lower": rank - 0.25,
                    "mean_rank_ci95_upper": rank + 0.25,
                    "bootstrap_mean_rank_std_ddof0": 0.1,
                    "bootstrap_replicates": 20000,
                    "random_seed": 20261212 + cohort_index,
                }
            )
        _write_rows(effects / spec["ranks"], RANK_FIELDS, rank_rows)

        effect_rows = []
        for model_a, model_b in itertools.combinations(models, 2):
            differences = [row[model_a] - row[model_b] for row in performance_rows]
            difference = statistics.median(differences)
            mean_difference = statistics.mean(differences)
            effect_rows.append(
                {
                    "cohort": cohort,
                    "scope": spec["scope"],
                    "task": spec["task"],
                    "metric": spec["metric"],
                    "difference_units": "accuracy proportion" if spec["task"] == "classification" else "R2 units",
                    "model_a": model_a,
                    "model_b": model_b,
                    "datasets": spec["datasets"],
                    "model_a_wins": 6,
                    "model_b_wins": 4,
                    "exact_ties": 0,
                    "mean_paired_difference_a_minus_b": mean_difference,
                    "mean_difference_ci95_lower": mean_difference - 0.01,
                    "mean_difference_ci95_upper": mean_difference + 0.01,
                    "median_paired_difference_a_minus_b": difference,
                    "median_difference_ci95_lower": difference - 0.015,
                    "median_difference_ci95_upper": difference + 0.015,
                    "matched_pairs_rank_biserial_a_minus_b": 0.4,
                    "rank_biserial_nonzero_pairs": spec["datasets"],
                    "bootstrap_replicates": 20000,
                    "random_seed": 20261212 + cohort_index,
                }
            )
        _write_rows(effects / spec["effects"], EFFECT_FIELDS, effect_rows)


def test_visualization_data_has_expected_cohorts_and_model_coverage(tmp_path):
    results = tmp_path / "results"
    _make_inputs(results)

    data = load_visualization_data(results)

    assert len(data["classification"].datasets) == 11
    assert len(data["regression_primary"].datasets) == 10
    assert len(data["regression_sensitivity"].datasets) == 12
    assert data["classification"].models == COHORT_SPECS["classification"]["models"]
    assert data["regression_primary"].models == COHORT_SPECS["regression_primary"]["models"]
    assert "FT-Transformer" not in data["regression_sensitivity"].models
    assert len(data["regression_sensitivity"].effect_rows) == 10


def test_scores_effect_direction_and_aileron_score_are_preserved(tmp_path):
    results = tmp_path / "results"
    _make_inputs(results)
    data = load_visualization_data(results)

    primary = data["regression_primary"]
    ailerons = next(row for row in primary.scores if row["dataset"] == "Ailerons")
    assert ailerons["TabNet"] == -54.549779
    assert ailerons["RandomForest"] == 0.45
    effect = next(
        row
        for row in primary.effect_rows
        if row["model_a"] == "RandomForest" and row["model_b"] == "GBT"
    )
    assert effect["median_paired_difference_a_minus_b"] < 0
    assert effect["model_a"] == "RandomForest" and effect["model_b"] == "GBT"
    assert effect["matched_pairs_rank_biserial_a_minus_b"] == 0.4


def test_regression_sensitivity_has_no_invented_ft_scores(tmp_path):
    results = tmp_path / "results"
    _make_inputs(results)
    sensitivity = load_visualization_data(results)["regression_sensitivity"]
    assert "FT-Transformer" not in sensitivity.models
    assert all("FT-Transformer" not in row for row in sensitivity.scores)
    assert {row["dataset"] for row in sensitivity.scores} >= {"isolet", "superconduct"}


def test_visualization_outputs_are_generated_in_requested_directory(tmp_path):
    results = tmp_path / "results"
    _make_inputs(results)
    output = results / "analysis_visualizations"

    _, paths = generate_visualizations(results, output_dir=output)

    assert len(paths) == 19
    assert {path.suffix for path in paths} == {".png", ".pdf", ".md"}
    assert all(path.is_file() and path.stat().st_size > 1000 for path in paths)
    assert {path.name for path in paths if path.suffix == ".png"} == {
        f"{cohort}_{figure}.png"
        for cohort in COHORT_SPECS
        for figure in ("average_rank_uncertainty", "performance_heatmap", "pairwise_median_effects")
    }
    assert (output / "methodology.md").is_file()


def test_regression_heatmap_and_effect_plot_render_deterministically(tmp_path):
    results = tmp_path / "results"
    _make_inputs(results)
    primary = load_visualization_data(results)["regression_primary"]
    output_a, output_b = tmp_path / "a", tmp_path / "b"

    heatmap_a = plot_performance_heatmap(primary, output_a)
    heatmap_b = plot_performance_heatmap(primary, output_b)
    effects_a = plot_pairwise_effects(primary, output_a)
    effects_b = plot_pairwise_effects(primary, output_b)

    for path_a, path_b in zip((*heatmap_a, *effects_a), (*heatmap_b, *effects_b)):
        digest_a = hashlib.sha256(path_a.read_bytes()).hexdigest()
        digest_b = hashlib.sha256(path_b.read_bytes()).hexdigest()
        assert digest_a == digest_b
