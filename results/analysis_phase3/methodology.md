# Phase 3 descriptive analysis

The analysis includes Random Forest, Gradient Boosting, XGBoost, MLP, and TabNet across all 23 datasets. All FT-Transformer records are excluded. The `metric` column records the held-out test metric used by each fit (accuracy for classification and R² for regression); higher is better.

For noise, each nonzero condition is paired with its same-dataset, same-model, same-seed zero-noise fit. Differences are perturbed minus baseline. Score and paired-difference means and sample standard deviations are calculated across the five seeds. Raw seed-level scores and differences are retained in JSON-valued CSV cells.

For rotation, scores and paired differences to the matching Gaussianized baseline are first summarized across the three model seeds within each rotation. The ten rotation-level means are then summarized with a mean and sample standard deviation. The per-dataset table includes the best and worst rotation means. All 30 raw scores and paired differences are retained in the per-rotation table.

For preprocessing, ordinary and Gaussianized unrotated fits are paired by model seed. Their raw scores, means, sample standard deviations, and the Gaussianized-minus-ordinary score differences are reported separately from rotation effects.

These are descriptive summaries across the specified seeds and rotations. They are not confidence intervals or hypothesis tests. No new experiments were run, and original result files were not modified.
