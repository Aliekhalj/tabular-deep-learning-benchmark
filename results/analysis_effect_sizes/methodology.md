# Paired effect sizes and uncertainty

## Source data and cohorts

Scores come only from validated completed experiment JSON records and use held-out `test_score`: accuracy for classification and R² for regression. The dataset is the paired sampling unit. Hyperparameter trials, epochs, and individual examples are never resampled. The same complete model-score vector is retained whenever a dataset is drawn. No score is assigned to failed, interrupted, or incomplete experiments.

The primary classification cohort has 11 datasets and six models. Primary regression has 10 datasets and six models. Supplementary regression sensitivity has 12 datasets and five models, excluding FT-Transformer. ISOLET and superconduct FT-Transformer results remain missing and are excluded; no scores are imputed.

## Paired differences and effect size

Each pair uses `model_a_test_score − model_b_test_score`; positive values favor model A. Mean and median paired differences are reported in score units. Their 95% percentile bootstrap intervals use 20,000 resamples by default. The base bootstrap seed is 20261212; each cohort's seed is derived by adding its zero-based cohort index: classification uses 20261212, primary regression uses 20261213, and supplementary regression sensitivity uses 20261214. Each replicate draws n datasets with replacement and applies the same sampled indices to every model. The mean or median is recalculated from the paired differences in each replicate; interval limits are the empirical 2.5th and 97.5th percentiles using linear quantiles.

The matched-pairs rank-biserial correlation is defined as `r_rb = (W+ − W−)/(W+ + W−)`, where W+ and W− are the sums of average ranks of positive and negative paired differences after ranking their absolute nonzero magnitudes. Exact zero differences are omitted, matching A3's Wilcox convention; ties among absolute nonzero differences receive average ranks. This definition yields values from −1 to +1, with positive values favoring model A. If all paired differences are zero, r_rb is defined as 0 because there are no signed ranks. This is a paired signed-rank effect size; no independent-sample effect size is used.

## Rank uncertainty

Within each dataset, models are ranked by descending score and exact score ties receive average ranks, consistent with A2. Each bootstrap replicate resamples whole datasets using the same index sample for all models, recalculates ranks within every sampled dataset, and averages each model's ranks. The tables report the observed mean rank, the 95% percentile bootstrap interval, and the population standard deviation (ddof=0) of bootstrap mean ranks.

## Limitations

These intervals describe dataset-resampling uncertainty for this selected benchmark collection and protocol, not uncertainty across all possible tabular datasets. With only 10 or 11 primary datasets, bootstrap distributions and percentile intervals can be unstable and should not be read as highly precise. The 12-dataset sensitivity interval is supplementary. Overlapping rank intervals are not a formal significance test, and interval overlap or non-overlap is not used to establish significance. The paired score intervals and rank intervals complement the A3 tests; they do not replace them.

The primary regression mean paired differences against TabNet are strongly influenced by Ailerons, where TabNet's completed test R² is −54.549779. This extreme negative score makes the means much larger than the median differences; it also produces wide, right-tailed bootstrap intervals for the means because some bootstrap replicates draw Ailerons more than once. Ailerons is retained because it is a valid completed experiment, not excluded as an outlier.
