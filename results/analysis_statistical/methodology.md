# Statistical analysis

## Data and experimental unit

The paired experimental unit is the dataset. Every score is the held-out `test_score` from a validated completed experiment JSON; accuracy is used for classification and R² for regression, with higher values better. Hyperparameter trials, epochs, and individual examples are not treated as independent observations. This selected benchmark supports conclusions about these datasets and this experimental protocol, not all possible tabular datasets.

The primary cohorts are classification (11 datasets, six models) and primary regression (10 datasets, six models). The regression sensitivity cohort uses 12 datasets and five models, excluding FT-Transformer, and is supplementary. The incomplete ISOLET and superconduct FT-Transformer regression runs have no score and are excluded from comparisons.

## Omnibus comparisons

The Friedman test compares within-dataset model ranks, using descending score order and average ranks for exact score ties. The reported chi-square statistic uses the standard tie correction; its p-value is the usual chi-square approximation with k−1 degrees of freedom. Because there are only 10 or 11 blocks, that asymptotic calibration may be inaccurate and power is limited.

We also report a within-dataset model-label permutation sensitivity test on the tie-adjusted Friedman statistic. It preserves each dataset's rank and tie pattern while permuting model labels within each dataset. Exhaustive enumeration is used only when the full (k!)^n assignment space is at most 1,000,000; otherwise a seeded Monte Carlo sample of 100,000 assignments is used, with the add-one p-value `(extreme + 1)/(resamples + 1)`. For the real six-model primary cohorts exhaustive enumeration is infeasible, so these permutation p-values are Monte Carlo estimates. Their randomization interpretation assumes model-label exchangeability within datasets under the null; this is a sensitivity analysis, not a way to remove the selected-dataset limitation. Holm adjustment is applied across the two primary omnibus p-values separately for the chi-square and permutation methods. The sensitivity omnibus results are supplementary and are not included in the primary correction family.

## Pairwise comparisons

Pairwise tests use paired test-score differences, oriented as model A minus model B, and are two-sided. The Wilcoxon signed-rank test omits exact zero differences (Wilcox convention), ranks absolute nonzero differences with average ranks for ties, and exhaustively enumerates all sign assignments. Its exact conditional p-value assumes independent, symmetrically distributed paired differences under the null. We cannot establish symmetry from only 10 or 11 selected, potentially heterogeneous datasets; treat Wilcoxon results cautiously and read them alongside the sign-test sensitivity results. The dataset panel may also contain related datasets, weakening the independence assumption. Results therefore concern the signed-rank null/pseudomedian, not an unrestricted difference in means.

An exact two-sided sign test is included as a sensitivity analysis. It omits exact zero differences and tests whether positive and negative differences are equally likely, without assuming symmetric difference magnitudes. It discards magnitude information and also has low power at these sample sizes.

Holm step-down correction is applied to the 15 pairwise Wilcoxon tests within each primary task. Sign-test sensitivity p-values are Holm-adjusted in their own 15-test families. The supplementary five-model regression cohort has separate Holm families of 10 tests for each pairwise method. Raw and adjusted p-values are both reported. No effect sizes or confidence intervals are computed in this stage.
