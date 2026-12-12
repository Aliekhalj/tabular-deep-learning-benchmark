# Descriptive performance analysis

Completed experiment JSON files are the only source of performance scores. The score field is `test_score`; classification uses accuracy and regression uses R². Higher values are better. Trial-level observations are not used.

Ties are defined by exact equality of the saved numeric test scores. Within each dataset, descending scores receive 1-based ranks; tied models receive the average of the positions they occupy. A model's mean rank is the arithmetic mean of its per-dataset ranks across the datasets in that comparison cohort. Pairwise win/tie/loss counts compare each model with each other model on each dataset in that cohort. Ties are counted once for each opponent, so counts sum to datasets × (models − 1) per model.

- `classification`: 11 datasets, 6 models; metric `accuracy`.
- `regression_primary`: 10 datasets, 6 models; metric `r2`.
- `regression_sensitivity`: 12 datasets, 5 models; metric `r2`.

The classification comparison includes datasets complete for all six models. The primary regression comparison includes datasets complete for all six models. The regression sensitivity comparison includes datasets complete for the five models other than FT-Transformer. The two incomplete FT-Transformer regression runs are listed separately; no score is imputed.

No inferential tests, confidence intervals, or p-values are computed in this stage.
