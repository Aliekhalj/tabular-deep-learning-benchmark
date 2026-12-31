# Benchmark visualizations

## Source tables and cohorts

Figures read the existing A2 dataset-by-model score CSVs under `results/analysis_descriptive/` and A4 rank-uncertainty and paired-effect CSVs under `results/analysis_effect_sizes/`. This visualization pipeline does not load experiment artifacts, recompute scores, or recalculate any A1–A4 statistic.

| Cohort | Datasets | Models | Metric | A2 score source | A4 uncertainty/effect sources |
|---|---:|---:|---|---|---|
| Classification | 11 | 6 | Accuracy (proportion; higher is better) | `classification_per_dataset.csv` | `classification_rank_uncertainty.csv`; `classification_pairwise_effect_sizes.csv` |
| Primary regression | 10 | 6 | R² (higher is better) | `regression_primary_per_dataset.csv` | `regression_primary_rank_uncertainty.csv`; `regression_primary_pairwise_effect_sizes.csv` |
| Supplementary regression sensitivity | 12 | 5 (FT-Transformer excluded) | R² (higher is better) | `regression_sensitivity_per_dataset.csv` | `regression_sensitivity_rank_uncertainty.csv`; `regression_sensitivity_pairwise_effect_sizes.csv` |

Model order follows A2: RandomForest, GBT, XGBoost, MLP, FT-Transformer, TabNet. The sensitivity cohort uses the same order with FT-Transformer omitted.

## Figure interpretation

Average-rank plots show A4 observed mean rank and its 95% dataset-bootstrap interval; lower rank is better. Interval overlap is not a significance test. Dataset-level heatmaps show the A2 held-out test scores numerically. Classification uses a 0–1 accuracy scale. Regression uses a common color range from −0.10 to 1.00; color values below −0.10 are clipped to the lower color boundary. Cell labels remain the actual unmodified scores. Thus the Ailerons TabNet value is visible numerically even though its color is clipped.

Pairwise effect plots use the A4 median paired difference and 95% bootstrap interval, preserving `model A − model B`; positive values favor model A. Matched-pairs rank-biserial correlation is shown beside each comparison. Intervals describe bootstrap uncertainty and are not hypothesis tests.

## Ailerons and limitations

Ailerons is retained in both regression cohorts because it is a valid completed experiment. Its extreme negative TabNet test R² strongly influences primary regression mean differences; the primary regression pairwise plot calls out this sensitivity. The heatmap keeps its actual score label and discloses the color clipping. No dataset or score is omitted or imputed by these figures.

These figures summarize the selected benchmark datasets and existing analysis outputs. Bootstrap intervals based on 10–12 datasets may be unstable and should not be read as precise population intervals. The figures do not establish generalization to all tabular datasets, and visual interval overlap is not a substitute for the A3 tests.
