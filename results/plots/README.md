# Benchmark plots

Every figure is saved as a 300 dpi PNG and vector PDF.
Phase 2 figures use the Phase 2 six-model cohorts. Phase 3 figures use only Random Forest, GBT, XGBoost, MLP, and TabNet; FT-Transformer is excluded.
Noise lines show medians across dataset-level paired changes; shaded regions show interquartile ranges. Rotation and preprocessing boxes summarize per-dataset values. These descriptive spreads are not confidence intervals.
Regression score differences use R² score units. Ailerons remains in the Phase 3 tables and plots. The Phase 2 heatmap color clipping and Ailerons handling are documented in `results/analysis_visualizations/methodology.md`.

| Figure stem (PNG and PDF) | Source table(s) | Meaning |
|---|---|---|
| `phase2_classification_performance_heatmap` | A2 classification per-dataset scores | Held-out accuracy by dataset and all six Phase 2 models. |
| `phase2_regression_primary_performance_heatmap` | A2 primary-regression per-dataset scores | Held-out R² by dataset in the complete six-model cohort. |
| `phase2_regression_sensitivity_performance_heatmap` | A2 regression-sensitivity per-dataset scores | Held-out R² for the five-model, 12-dataset cohort. |
| `phase2_classification_mean_rank` | A4 classification rank uncertainty | Observed mean rank and dataset-bootstrap interval. |
| `phase2_regression_primary_mean_rank` | A4 primary-regression rank uncertainty | Observed mean rank and dataset-bootstrap interval. |
| `phase2_regression_sensitivity_mean_rank` | A4 regression-sensitivity rank uncertainty | Observed mean rank and dataset-bootstrap interval. |
| `phase2_classification_pairwise_effects` | A4 classification pairwise effects | Median paired effects and bootstrap intervals. |
| `phase2_regression_primary_pairwise_effects` | A4 primary-regression pairwise effects | Median paired effects and bootstrap intervals. |
| `phase2_regression_sensitivity_pairwise_effects` | A4 regression-sensitivity pairwise effects | Median paired effects and bootstrap intervals. |
| `phase2_primary_omnibus_tests` | A3 omnibus_results.csv | Primary-cohort Holm-adjusted Friedman and permutation p-values. |
| `phase3_noise_classification` | Phase 3 noise_per_dataset.csv | Dataset-level paired accuracy changes as noise features increase. |
| `phase3_noise_regression` | Phase 3 noise_per_dataset.csv | Dataset-level paired R² changes as noise features increase. |
| `phase3_rotation_classification` | Phase 3 rotation_per_dataset.csv | Per-dataset accuracy change under rotation versus Gaussianized baseline. |
| `phase3_rotation_regression` | Phase 3 rotation_per_dataset.csv | Per-dataset R² change under rotation versus Gaussianized baseline. |
| `phase3_preprocessing_classification` | Phase 3 preprocessing_per_dataset.csv | Ordinary versus Gaussianized preprocessing accuracy changes. |
| `phase3_preprocessing_regression` | Phase 3 preprocessing_per_dataset.csv | Ordinary versus Gaussianized preprocessing R² changes. |
