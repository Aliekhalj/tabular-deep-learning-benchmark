# Tabular Deep Learning Benchmark

A reproducible benchmark comparing deep-learning models with tree-based methods on tabular classification and regression datasets.

## Research Objective

This project investigates whether modern deep-learning architectures for tabular data can compete with or outperform traditional tree-based models.

The benchmark compares six models across 23 OpenML datasets:

- Random Forest
- Gradient Boosting Trees (GBT)
- XGBoost
- Multi-Layer Perceptron (MLP)
- FT-Transformer
- TabNet

The benchmark includes both classification and regression tasks. Results should be analyzed separately by task type because their evaluation metrics are different.

## Models

| Model | Family | Implementation |
|---|---|---|
| Random Forest | Tree-based | scikit-learn |
| GBT | Tree-based | scikit-learn |
| XGBoost | Tree-based | XGBoost |
| MLP | Deep learning | PyTorch |
| FT-Transformer | Deep learning | `rtdl_revisiting_models` |
| TabNet | Deep learning | `pytorch-tabnet` |

The MLP is implemented in PyTorch rather than using scikit-learn's MLP estimator.

## Datasets

The benchmark uses 23 datasets retrieved from OpenML.

| Dataset | OpenML ID | Task | Expected rows | Features |
|---|---:|---|---:|---:|
| bank_marketing | 44126 | Classification | 10,578 | 7 |
| california | 44025 | Regression | 20,640 | 8 |
| magic_telescope | 44125 | Classification | 13,376 | 10 |
| electricity | 44120 | Classification | 38,474 | 7 |
| house_16H | 44123 | Classification | 13,488 | 16 |
| credit | 44089 | Classification | 16,714 | 10 |
| phoneme | 44127 | Classification | 3,172 | 5 |
| wine | 44091 | Classification | 2,554 | 11 |
| cpu_act | 44132 | Regression | 8,192 | 21 |
| elevators | 44134 | Regression | 16,599 | 16 |
| wine_quality | 44136 | Regression | 6,497 | 11 |
| diamonds | 44140 | Regression | 53,940 | 6 |
| isolet | 44135 | Regression | 7,797 | 613 |
| pol | 44122 | Classification | 10,082 | 26 |
| kdd_ipums_la_97-small | 44124 | Classification | 5,188 | 20 |
| eye_movements | 44130 | Classification | 7,608 | 20 |
| jannis | 44131 | Classification | 57,580 | 54 |
| Ailerons | 44137 | Regression | 13,750 | 33 |
| house_sales | 44144 | Regression | 21,613 | 15 |
| MiamiHousing2016 | 44147 | Regression | 13,932 | 13 |
| superconduct | 44148 | Regression | 21,263 | 79 |
| fifa | 44026 | Regression | 18,063 | 5 |
| Brazilian_houses | 44141 | Regression | 10,692 | 8 |

The configured dataset metadata includes expected row and feature counts, which are checked during loading. The benchmark uses at most 10,000 observations per dataset. Rows containing missing feature or target values are dropped.

According to the configured OpenML metadata, the selected datasets have numerical input features. Categorical preprocessing is implemented for neural models, but is not exercised by these 23 datasets.

## Experimental Methodology

### Data splitting

Each dataset is divided into:

- **70% development data**
- **30% held-out test data**

The development partition is further split into training and validation subsets:

- Approximately **61% of the full dataset** for training
- Approximately **9% of the full dataset** for validation

Classification splits are stratified.

The test partition is not used for hyperparameter tuning, early stopping, or model selection.

### Hyperparameter tuning

The default configuration uses 50 tuning trials per dataset/model combination.

Hyperparameters are selected using the validation partition. The selection metric is:

- **Classification:** Accuracy
- **Regression:** R²

Both metrics are maximized.

Neural models use their training loss for optimization and early stopping. Validation Accuracy or R² is used for model selection.

### Final refit and evaluation

After hyperparameter selection:

1. The selected configuration is refitted using the complete 70% development partition.
2. The selected training duration is used for the final refit.
3. The held-out test partition is evaluated once.

The test score is not used to select configurations.

### Random seeds

| Purpose | Seed |
|---|---:|
| Master seed | 42 |
| Validation split | 501 |
| Hyperparameter search | 502 |

### Neural preprocessing

Numerical preprocessing for MLP, FT-Transformer, and TabNet includes:

- Median imputation fitted on training data only, including replacement of infinite values.
- Gaussian Quantile Transformation with a normal output distribution.
- At most 1,000 quantiles, fitted using training data only.
- The fitted transformation is applied to validation and test data without refitting.

Categorical features, when present, are integer-encoded using training data only. Index `0` is reserved for missing or unseen categories; observed categories start at `1`.

Tree-based models use their own preprocessing pipeline and retain the original feature representation.

Regression targets are not scaled.

Further methodological details and implementation decisions are documented in [`docs/decisions.md`](docs/decisions.md).

## Model Configurations

The following are the configured baseline values. Hyperparameter tuning may select different values.

### FT-Transformer

- 3 Transformer blocks
- Embedding dimension: 192
- 8 attention heads
- Attention dropout: 0.2
- Feed-forward hidden-dimension multiplier: approximately 1.333
- ReGLU activation
- Feed-forward dropout: 0.1
- Residual dropout: 0.0
- Optimizer: AdamW
- Learning rate: 0.0001
- Weight decay: 0.00001
- Batch size: 256
- Early-stopping patience: 40

### TabNet

- `n_d = 8`
- `n_a = 8`
- `n_steps = 3`
- `gamma = 1.3`
- `n_independent = 2`
- `n_shared = 2`
- `lambda_sparse = 0.001`
- `mask_type = sparsemax`
- Optimizer: Adam
- Learning rate: 0.02
- Batch size: 256
- Virtual batch size: 64
- Early-stopping patience: 20

### XGBoost

The configured XGBoost settings use histogram-based tree construction (`tree_method = "hist"`) and request CUDA execution (`device = "cuda"`).

## Project Structure

```text
.
├── configs/
│   ├── benchmark.toml
│   ├── datasets.toml
│   └── models/
│       ├── ft_transformer.toml
│       ├── tabnet.toml
│       └── xgboost.toml
├── data/
│   └── openml_cache/
├── docs/
│   └── decisions.md
├── logs/
├── results/
│   ├── experiments/
│   ├── failures/
│   └── summary.csv
├── src/
│   └── tabular_benchmark/
│       ├── data/
│       ├── experiments/
│       └── models/
├── tests/
├── pyproject.toml
└── README.md
```

- `configs/`: Dataset, benchmark, and model configurations.
- `src/tabular_benchmark/data/`: Dataset loading and preprocessing.
- `src/tabular_benchmark/models/`: Model implementations and training logic.
- `src/tabular_benchmark/experiments/`: Experiment runner and benchmark orchestration.
- `tests/`: Automated tests.
- `results/experiments/`: Individual experiment result JSON files.
- `results/failures/`: Failure records for experiments that raise exceptions.
- `results/summary.csv`: Aggregated experiment results.
- `logs/`: Local benchmark execution logs.

## Environment Setup

The project uses Python 3.12 and `uv` for environment and dependency management.

Install dependencies:

```bash
uv sync
```

Run the test suite:

```bash
uv run pytest
```

## Running the Benchmark

Run all configured datasets and all six models:

```bash
uv run python -m tabular_benchmark.experiments.benchmark
```

Run selected datasets and models:

```bash
uv run python -m tabular_benchmark.experiments.benchmark \
    --datasets wine california \
    --models MLP FT-Transformer
```

Select the execution device:

```bash
uv run python -m tabular_benchmark.experiments.benchmark --device cuda
```

Supported device values are `auto`, `cpu`, and `cuda`.

Override the number of tuning trials and maximum training epochs:

```bash
uv run python -m tabular_benchmark.experiments.benchmark \
    --n-trials 10 \
    --max-epochs 50
```

Available command-line options:

| Option | Description |
|---|---|
| `--datasets` | Dataset names; defaults to all configured datasets. |
| `--models` | Model names; defaults to all six models. |
| `--results-dir` | Results directory; defaults to `./results`. |
| `--device` | Execution device: `auto`, `cpu`, or `cuda`. |
| `--n-jobs` | Number of parallel jobs; defaults to `-1`. |
| `--overwrite` | Rerun experiments even if result files already exist. |
| `--verbose` | Enable debug-level logging. |
| `--n-trials` | Override the number of tuning trials per experiment. |
| `--max-epochs` | Override the maximum training epochs. |

By default, experiments with existing result JSON files are skipped. Use `--overwrite` to rerun them.

The runner does not checkpoint individual tuning trials. If an experiment is interrupted before its result JSON is written, rerunning that experiment starts its tuning process again.

## Results

Each successful experiment produces a JSON file:

```text
results/experiments/<dataset>/<model>.json
```

Failed experiments are recorded separately:

```text
results/failures/<dataset>/<model>.json
```

The aggregated summary is:

```text
results/summary.csv
```

The summary contains the dataset, task, model, selection metric, best validation score, test score, best trial number, tuning duration, refit duration, total duration, and status.

## Phase 2 Execution Status

The benchmark execution covered:

- 23 configured datasets
- 6 models
- 138 planned dataset/model combinations
- 136 completed experiment result files
- 136 corresponding data rows in `results/summary.csv`

Two FT-Transformer experiments did not produce completed result files:

1. **ISOLET:** The experiment terminated during tuning with a CUDA out-of-memory error. The failure record reports an attempted allocation of approximately 790 MiB when approximately 657 MiB of GPU memory was free.
2. **superconduct:** The experiment was interrupted by a power outage during tuning. The execution log records progress through trial 47, but no completed result JSON was produced.

These two combinations are treated as incomplete experiments, not as model scores. No test score is assigned to either one.

A structural and numerical consistency audit verified that all 136 completed JSON result files correspond to exactly 136 CSV rows, with no duplicate records or field mismatches.

This audit verifies consistency between the result files and the summary CSV. It does not, by itself, establish scientific validity or determine which model performs best.

## References

- Gorishniy, Y., et al. (2021). *Revisiting Deep Learning Models for Tabular Data*. Advances in Neural Information Processing Systems.
- Arik, S. Ö., and Pfister, T. (2021). *TabNet: Attentive Interpretable Tabular Learning*. Proceedings of the AAAI Conference on Artificial Intelligence.