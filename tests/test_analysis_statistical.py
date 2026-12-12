import math

import numpy as np

from tabular_benchmark.analysis.statistical import (
    _exact_sign_test,
    _exact_wilcoxon,
    _friedman_permutation_test,
    _holm_adjust,
    build_statistical_analysis,
)
from tabular_benchmark.analysis.performance import _make_comparison, PerformanceAnalysis


def test_holm_adjustment_matches_known_step_down_values():
    # Independently calculated: .01*3=.03; .03*2=.06; .04*1=.04,
    # followed by the monotone step-down maximum.
    assert _holm_adjust([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]


def test_exact_wilcoxon_handles_tied_absolute_differences():
    result = _exact_wilcoxon([1.0, 1.0])
    assert result == {"n_nonzero": 2, "n_zero": 0, "w_plus": 3.0, "p_raw": 0.5}


def test_exact_wilcoxon_omits_zero_differences_and_reports_them():
    result = _exact_wilcoxon([1.0, 0.0, -1.0])
    assert result["n_nonzero"] == 2
    assert result["n_zero"] == 1
    assert result["w_plus"] == 1.5
    assert result["p_raw"] == 1.0


def test_exact_wilcoxon_all_zero_differences_returns_no_evidence():
    result = _exact_wilcoxon([0.0, 0.0, 0.0])
    assert result == {"n_nonzero": 0, "n_zero": 3, "w_plus": 0.0, "p_raw": 1.0}


def test_sign_test_is_exact_and_omits_ties():
    result = _exact_sign_test([1, 1, 1, 1, 1, 0])
    assert result == {"n_positive": 5, "n_negative": 0, "n_zero": 1, "p_raw": 0.0625}


def test_small_friedman_permutation_space_is_exhaustively_enumerated():
    scores = [[0.9, 0.8, 0.7]] * 3
    result = _friedman_permutation_test(scores, exact_limit=1_000)
    assert result["statistic"] == 6.0
    assert result["method"] == "exact_within_dataset_permutation"
    assert result["permutations"] == 216
    assert math.isclose(result["p_raw"], 1 / 36, rel_tol=0, abs_tol=1e-15)


def test_friedman_monte_carlo_permutation_is_reproducible():
    scores = [[0.9, 0.8, 0.7], [0.9, 0.75, 0.6], [0.8, 0.7, 0.6]]
    first = _friedman_permutation_test(scores, n_resamples=500, seed=17, exact_limit=1)
    second = _friedman_permutation_test(scores, n_resamples=500, seed=17, exact_limit=1)
    assert first == second
    assert first["method"] == "monte_carlo_within_dataset_permutation"
    assert first["permutations"] == 500
    assert 0 < first["p_raw"] <= 1


def test_friedman_accepts_exact_ties_and_returns_valid_probability():
    scores = [[0.9, 0.9, 0.4], [0.9, 0.8, 0.8], [0.7, 0.7, 0.7]]
    result = _friedman_permutation_test(scores, n_resamples=100, seed=4, exact_limit=1)
    assert np.isfinite(result["statistic"])
    assert 0 <= result["p_raw"] <= 1


def test_holm_families_cover_primary_omnibus_and_pairwise_tests():
    models6 = ("a", "b", "c", "d", "e", "f")
    models5 = models6[:-1]

    def comparison(name, task, models):
        experiments = {
            (f"d{dataset}", model): {"test_score": 1.0 / (index + dataset + 1)}
            for dataset in range(3)
            for index, model in enumerate(models)
        }
        return _make_comparison(
            name=name,
            task=task,
            datasets=("d0", "d1", "d2"),
            models=models,
            experiments=experiments,
        )

    performance = PerformanceAnalysis(
        comparisons={
            "classification": comparison("classification", "classification", models6),
            "regression_primary": comparison("regression_primary", "regression", models6),
            "regression_sensitivity": comparison("regression_sensitivity", "regression", models5),
        },
        incomplete_regression_ft=(),
    )
    result = build_statistical_analysis(performance, n_resamples=25, seed=3)

    assert len(result.omnibus_rows) == 3
    primary = [row for row in result.omnibus_rows if row["scope"] == "primary"]
    for raw_field, adjusted_field in (
        ("friedman_p_raw", "friedman_p_holm_primary"),
        ("permutation_p_raw", "permutation_p_holm_primary"),
    ):
        expected = _holm_adjust([row[raw_field] for row in primary])
        assert [row[adjusted_field] for row in primary] == expected

    for cohort, expected_size in (("classification", 15), ("regression_primary", 15), ("regression_sensitivity", 10)):
        rows = [row for row in result.pairwise_rows if row["cohort"] == cohort]
        assert len(rows) == expected_size
        assert [row["wilcoxon_p_holm"] for row in rows] == _holm_adjust(
            [row["wilcoxon_p_raw"] for row in rows]
        )
        assert [row["sign_test_p_holm"] for row in rows] == _holm_adjust(
            [row["sign_test_p_raw"] for row in rows]
        )
