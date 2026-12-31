# Phase 3 descriptive results interpretation

## Scope and reading the numbers

This report uses only the generated Phase 3 tables in this directory and includes Random Forest, Gradient Boosting (GBT), XGBoost, MLP, and TabNet on all 23 datasets. FT-Transformer is excluded. The 23 datasets comprise 11 classification datasets (accuracy) and 12 regression datasets (R²). Results are descriptive; no significance tests or confidence intervals were calculated here.

For robustness comparisons, a difference is the perturbed score minus its paired baseline score. A positive difference favors the perturbed condition. For preprocessing, the difference is Gaussianized minus ordinary, so positive values favor Gaussianized preprocessing. “Mean” and “median” below summarize the per-dataset mean paired differences, giving each dataset equal weight. A cell shows mean / median in the metric's native units. For accuracy, 0.01 is one percentage point. R² is unbounded and can be negative, so large R² differences need particular care.

## Noise-feature injection

The tables show average and median dataset-level paired changes at each added-noise level. Each mean and median is over 11 classification or 12 regression datasets; the underlying row-level score and difference summaries use five matched seeds.

### Classification accuracy change

| Model | 5 features | 10 features | 20 features | 50 features |
|---|---:|---:|---:|---:|
| Random Forest | −0.0061 / −0.0030 | −0.0107 / −0.0039 | −0.0149 / −0.0058 | −0.0212 / −0.0095 |
| GBT | −0.0091 / −0.0023 | −0.0114 / −0.0031 | −0.0165 / −0.0043 | −0.0213 / −0.0073 |
| XGBoost | −0.0082 / −0.0037 | −0.0122 / −0.0043 | −0.0140 / −0.0068 | −0.0179 / −0.0064 |
| MLP | −0.0168 / −0.0061 | −0.0264 / −0.0101 | −0.0388 / −0.0207 | −0.0602 / −0.0456 |
| TabNet | −0.0130 / −0.0037 | −0.0231 / −0.0116 | −0.0343 / −0.0170 | −0.0508 / −0.0291 |

For all five models, the average accuracy change is negative at all levels. The typical (median) loss also grows as more noise features are added. By median change, Random Forest is least affected at 5 features, GBT at 10 and 20, and XGBoost at 50. MLP has the largest median loss at every level. At 50 features, 10 or 11 of 11 datasets show a decrease for each model.

### Regression R² change

| Model | 5 features | 10 features | 20 features | 50 features |
|---|---:|---:|---:|---:|
| Random Forest | −0.0078 / −0.0032 | −0.0129 / −0.0067 | −0.0220 / −0.0100 | −0.0390 / −0.0158 |
| GBT | −0.0091 / −0.0038 | −0.0141 / −0.0067 | −0.0193 / −0.0113 | −0.0267 / −0.0166 |
| XGBoost | −0.0077 / −0.0038 | −0.0120 / −0.0057 | −0.0160 / −0.0084 | −0.0221 / −0.0120 |
| MLP | −0.0200 / −0.0133 | −0.0405 / −0.0191 | −0.0451 / −0.0325 | −0.0708 / −0.0604 |
| TabNet | **+25.0101 / +0.0013** | **+22.1821 / −0.0075** | **−111.5436 / −0.0112** | **+25.0694 / −0.0144** |

For the other four models, average and median changes are negative at every level. XGBoost has the least negative median change at 10, 20, and 50 features; TabNet's 5-feature median is slightly positive. MLP has the largest median loss at every level. TabNet's arithmetic means are not representative: Ailerons has extreme, seed-sensitive R² changes that dominate the mean, and even reverse its direction between levels. The median changes remain near zero to modestly negative.

At 50 features, the largest average dataset-level accuracy losses include Phoneme for MLP (−0.1643), TabNet (−0.1979), and Random Forest (−0.0792); Electricity for GBT (−0.0657); and Eye Movements for XGBoost (−0.0491). For regression, Wine Quality is the largest-loss dataset at 50 features for GBT (−0.1580), XGBoost (−0.1413), MLP (−0.2293), and TabNet (−0.2057); California is the largest Random Forest loss (−0.1550).

### Ailerons and TabNet noise results

TabNet's Ailerons zero-noise mean R² is −323.0895. Its mean paired differences are +300.2057, +266.3641, −1338.1050, and +301.5246 at 5, 10, 20, and 50 noise features. At 5 features, seed-level differences range from −48.7068 to +1338.4785; at 20 features, they include −8274.5686 and +1391.4908. Those values explain the very large and direction-changing means. They do not show a dependable improvement from adding noise. Ailerons remains included as a valid completed dataset result.

## Orthogonal feature rotation

Rotation changes are paired against the Gaussianized, unrotated baseline. Each rotation-level value first averages the three matched model seeds; the table below summarizes the ten rotation-level differences per dataset and then equally averages datasets. The “positive datasets” column counts datasets whose mean paired rotation change is above zero.

| Metric | Model | Mean Δ | Median Δ | Positive datasets |
|---|---|---:|---:|---:|
| Accuracy | Random Forest | −0.0376 | −0.0207 | 0 / 11 |
| Accuracy | GBT | −0.0457 | −0.0203 | 0 / 11 |
| Accuracy | XGBoost | −0.0383 | −0.0221 | 0 / 11 |
| Accuracy | MLP | −0.0008 | +0.0005 | 7 / 11 |
| Accuracy | TabNet | −0.0075 | −0.0050 | 2 / 11 |
| R² | Random Forest | −0.0704 | −0.0603 | 0 / 12 |
| R² | GBT | −0.0627 | −0.0533 | 0 / 12 |
| R² | XGBoost | −0.0562 | −0.0436 | 0 / 12 |
| R² | MLP | +0.0099 | +0.0003 | 6 / 12 |
| R² | TabNet | −0.5921 | −0.0129 | 1 / 12 |

By median paired change, MLP is least affected by rotation for both tasks. For classification, XGBoost has the most negative median change, though the tree-model mean changes are all negative. For regression, Random Forest has the most negative median change. TabNet's much worse regression mean is driven by Ailerons; its median is far closer to zero. These results suggest that rotation sensitivity differs by model and dataset. They do not establish that MLP is generally invariant to rotation.

Dataset exceptions are concentrated. On classification dataset Pol, mean rotation changes are −0.1773 for Random Forest, −0.1563 for GBT, −0.1609 for XGBoost, and −0.0311 for TabNet; MLP changes by only −0.0078. On regression, ISOLET has the largest rotation loss for Random Forest (−0.2407), GBT (−0.1931), XGBoost (−0.1490), and MLP (−0.0066). TabNet's most negative regression result is Ailerons (−6.9142 mean paired change). Its Ailerons rotation-level mean score has SD 14.6843 across rotations, with the best rotation mean −1.3475 and worst −45.8522. This is substantial observed rotation variability for that dataset/model cell.

## Ordinary versus Gaussianized preprocessing

These are seed-matched Phase 3 baseline comparisons. They do not compare against the historical Phase 2 test score. Each entry is mean / median of the 11 classification or 12 regression dataset-level Gaussianized-minus-ordinary differences.

| Metric | Model | Mean Δ | Median Δ | Datasets with Gaussianized score higher |
|---|---|---:|---:|---:|
| Accuracy | Random Forest | +0.0003 | 0.0000 | 5 / 11 |
| Accuracy | GBT | +0.0006 | +0.0001 | 6 / 11 |
| Accuracy | XGBoost | +0.00005 | 0.0000 | 3 / 11 |
| Accuracy | MLP | +0.0017 | +0.0006 | 7 / 11 |
| Accuracy | TabNet | +0.0034 | −0.0004 | 5 / 11 |
| R² | Random Forest | +0.0001 | +0.0001 | 8 / 12 |
| R² | GBT | +0.0002 | +0.0001 | 8 / 12 |
| R² | XGBoost | −0.00009 | 0.0000 | 3 / 12 |
| R² | MLP | +0.0089 | +0.0008 | 8 / 12 |
| R² | TabNet | +1.4366 | +0.0023 | 6 / 12 |

For classification, changes are small in absolute accuracy, and direction is mixed. MLP has the largest median change, while TabNet's larger mean than median indicates skew from dataset-level differences. For regression, most median differences are also small. TabNet's mean is exceptionally large relative to its median because Ailerons contributes +17.1805. Its Ailerons ordinary mean R² is −21.0003 and Gaussianized mean R² is −3.8198. This is a preprocessing-baseline result, not a rotation effect; the two contrasts are kept separate.

## What these results support

- On this selected cohort and these fixed fits, adding noise generally lowers performance. The tendency is clearer at higher noise levels and in the medians, especially for MLP. Dataset-level exceptions remain.
- Rotation's observed effect is model- and dataset-dependent. MLP has near-zero median changes in both tasks, while several tree-model accuracy changes and most tree-model regression changes are negative.
- Gaussianized preprocessing usually changes the score only slightly in the median, but individual dataset/model cells can change substantially. Ailerons with TabNet is the clearest example.
- The three model seeds and ten rotations quantify variability within these specified Phase 3 fits. They do not create additional independent datasets.

## What these results do not establish

There are no statistical tests in this report, so no difference is described as statistically significant. The averages and medians are descriptive summaries, and the strongly skewed TabNet/Ailerons values make mean-only comparisons especially unreliable. The comparisons use the selected 23 datasets, a single established split, frozen Phase 2 configurations, and the specified seeds and perturbations. They do not establish performance for all tabular datasets, prove a causal mechanism, or show that one model is universally most robust. Raw seed-level and rotation-level values should be consulted alongside aggregate summaries, particularly for Ailerons.

## Source files

- `noise_per_dataset.csv`
- `rotation_per_rotation.csv`
- `rotation_per_dataset.csv`
- `preprocessing_per_dataset.csv`
- `methodology.md`
