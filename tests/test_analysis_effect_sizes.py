import math

import numpy as np

from tabular_benchmark.analysis.effect_sizes import (
    _bootstrap_indices,
    _bootstrap_score_vectors,
    _paired_rank_biserial,
    build_effect_size_analysis,
)
from tabular_benchmark.analysis.performance import PerformanceAnalysis, _make_comparison


def _comparison(name, task, models, rows, datasets=None):
    dataset_names = datasets or tuple(f"d{i}" for i in range(len(rows)))
    experiments = {
        (dataset, model): {"test_score": score}
        for dataset, row in zip(dataset_names, rows)
        for model, score in zip(models, row)
    }
    return _make_comparison(
        name=name,
        task=task,
        datasets=dataset_names,
        models=models,
        experiments=experiments,
    )


def _performance(classification, regression, sensitivity):
    return PerformanceAnalysis(
        comparisons={
            "classification": classification,
            "regression_primary": regression,
            "regression_sensitivity": sensitivity,
        },
        incomplete_regression_ft=(),
    )


def test_paired_difference_direction_mean_median_and_rank_biserial():
    models = ("A", "B")
    classification = _comparison(
        "classification", "classification", models,
        [[0.9, 0.7], [0.6, 0.8], [0.7, 0.6]],
    )
    regression = _comparison("regression_primary", "regression", models, [[0.2, 0.1]])
    sensitivity = _comparison("regression_sensitivity", "regression", models, [[0.2, 0.1]])
    result = build_effect_size_analysis(
        _performance(classification, regression, sensitivity), n_bootstrap=1000, seed=7
    )
    row = result.pairwise_rows["classification"][0]
    assert row["model_a"] == "A" and row["model_b"] == "B"
    assert math.isclose(row["mean_paired_difference_a_minus_b"], 1 / 30)
    assert math.isclose(row["median_paired_difference_a_minus_b"], 0.1)
    assert row["model_a_wins"] == 2
    assert row["model_b_wins"] == 1
    assert row["matched_pairs_rank_biserial_a_minus_b"] == 1 / 6


def test_rank_biserial_uses_wilcoxon_zero_and_tied_rank_conventions():
    # |2| and |-2| tie at average rank 2.5, |1| gets rank 1, and zero is omitted.
    assert _paired_rank_biserial([2.0, -2.0, 1.0, 0.0]) == 1 / 6
    assert _paired_rank_biserial([-2.0, 2.0, -1.0, 0.0]) == -1 / 6


def test_rank_biserial_all_zero_differences_is_defined_as_zero():
    assert _paired_rank_biserial([0.0, 0.0]) == 0.0


def test_bootstrap_resamples_complete_paired_score_vectors():
    matrix = np.array([[10.0, 9.0], [100.0, 99.0], [1000.0, 999.0]])
    rng = np.random.default_rng(42)
    indices = _bootstrap_indices(3, 50, rng)
    samples = _bootstrap_score_vectors(matrix, indices)
    assert samples.shape == (50, 3, 2)
    for replicate, sampled_indices in zip(samples, indices):
        assert np.array_equal(replicate, matrix[sampled_indices])
        assert np.all(replicate[:, 0] - replicate[:, 1] == 1.0)


def test_paired_bootstrap_intervals_collapse_for_constant_paired_differences():
    models = ("A", "B")
    scores = [[10.0, 9.0], [100.0, 99.0], [1000.0, 999.0]]
    comp = _comparison("classification", "classification", models, scores)
    other = _comparison("other", "regression", models, scores)
    analysis = build_effect_size_analysis(
        _performance(comp, other, other), n_bootstrap=500, seed=21
    )
    pair = analysis.pairwise_rows["classification"][0]
    assert pair["mean_paired_difference_a_minus_b"] == 1.0
    assert pair["median_paired_difference_a_minus_b"] == 1.0
    assert pair["mean_difference_ci95_lower"] == pair["mean_difference_ci95_upper"] == 1.0
    assert pair["median_difference_ci95_lower"] == pair["median_difference_ci95_upper"] == 1.0


def test_average_rank_ties_and_rank_uncertainty_are_recomputed_per_replicate():
    models = ("A", "B", "C")
    rows = [[0.9, 0.9, 0.2], [0.9, 0.9, 0.2], [0.9, 0.9, 0.2]]
    comp = _comparison("classification", "classification", models, rows)
    other = _comparison("other", "regression", models, rows)
    result = build_effect_size_analysis(
        _performance(comp, other, other), n_bootstrap=500, seed=2
    )
    ranks = {row["model"]: row for row in result.rank_rows["classification"]}
    assert ranks["A"]["observed_mean_rank"] == 1.5
    assert ranks["B"]["observed_mean_rank"] == 1.5
    assert ranks["C"]["observed_mean_rank"] == 3.0
    assert ranks["A"]["mean_rank_ci95_lower"] == ranks["A"]["mean_rank_ci95_upper"] == 1.5
    assert ranks["A"]["bootstrap_mean_rank_std_ddof0"] == 0.0


def test_small_sample_and_all_equal_scores_have_finite_intervals():
    models = ("A", "B", "C")
    one = _comparison("classification", "classification", models, [[0.5, 0.5, 0.5]])
    other = _comparison("other", "regression", models, [[-1.0, -1.0, -1.0]])
    result = build_effect_size_analysis(
        _performance(one, other, other), n_bootstrap=50, seed=5
    )
    pair = result.pairwise_rows["classification"][0]
    assert pair["datasets"] == 1
    assert pair["mean_difference_ci95_lower"] == pair["mean_difference_ci95_upper"] == 0.0
    assert pair["matched_pairs_rank_biserial_a_minus_b"] == 0.0
    assert all(
        math.isfinite(row["mean_rank_ci95_lower"])
        and math.isfinite(row["mean_rank_ci95_upper"])
        and row["bootstrap_mean_rank_std_ddof0"] == 0.0
        for row in result.rank_rows["classification"]
    )


def test_bootstrap_is_deterministic_for_a_fixed_seed():
    models = ("A", "B", "C")
    comp = _comparison(
        "classification", "classification", models,
        [[0.8, 0.7, 0.5], [0.6, 0.75, 0.4], [0.7, 0.65, 0.5]],
    )
    other = _comparison("other", "regression", models, [[0.8, 0.7, 0.5], [0.6, 0.75, 0.4]])
    performance = _performance(comp, other, other)
    first = build_effect_size_analysis(performance, n_bootstrap=300, seed=901)
    second = build_effect_size_analysis(performance, n_bootstrap=300, seed=901)
    assert first == second


def test_expected_cohort_sizes_model_coverage_and_no_incomplete_ft_scores():
    models6 = ("RandomForest", "GBT", "XGBoost", "MLP", "FT-Transformer", "TabNet")
    models5 = tuple(model for model in models6 if model != "FT-Transformer")
    cls_rows = [[0.9 - j * 0.05 + i * 0.001 for j in range(6)] for i in range(11)]
    reg_rows = [[0.8 - j * 0.04 + i * 0.001 for j in range(6)] for i in range(10)]
    sensitivity_rows = [[0.8 - j * 0.04 + i * 0.001 for j in range(5)] for i in range(12)]
    class_comp = _comparison("classification", "classification", models6, cls_rows)
    reg_comp = _comparison("regression_primary", "regression", models6, reg_rows)
    sens_datasets = tuple(f"reg{i}" for i in range(10)) + ("isolet", "superconduct")
    sens_comp = _comparison(
        "regression_sensitivity", "regression", models5, sensitivity_rows, sens_datasets
    )
    result = build_effect_size_analysis(
        _performance(class_comp, reg_comp, sens_comp), n_bootstrap=20, seed=3
    )
    assert [row["datasets"] for row in result.pairwise_rows["classification"]] == [11] * 15
    assert [row["datasets"] for row in result.pairwise_rows["regression_primary"]] == [10] * 15
    assert [row["datasets"] for row in result.pairwise_rows["regression_sensitivity"]] == [12] * 10
    assert len(result.rank_rows["classification"]) == 6
    assert len(result.rank_rows["regression_primary"]) == 6
    assert len(result.rank_rows["regression_sensitivity"]) == 5
    assert all(
        "FT-Transformer" not in (row["model_a"], row["model_b"])
        for row in result.pairwise_rows["regression_sensitivity"]
    )
    assert {row["model"] for row in result.rank_rows["regression_sensitivity"]} == set(models5)
