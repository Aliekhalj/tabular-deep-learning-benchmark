# Methodological Decisions

## Numerical Feature Preprocessing

**Decision:** Use Gaussian quantile transformation for numerical features supplied to neural-network models.

### Procedure

1. Fit numerical median imputation values using the training partition only.
2. Replace missing and infinite numerical values using the fitted training medians.
3. Fit `sklearn.preprocessing.QuantileTransformer` on the imputed training features.
4. Configure the transformer with:
   - `output_distribution="normal"`
   - `n_quantiles=min(1000, n_training_samples)`
   - `subsample=10000`
   - `random_state=42`
5. Apply the fitted transformer to training, validation, and test partitions without refitting.

### Categorical Features

Categorical features retain integer encoding:

- Category indices start at 1.
- Index 0 is reserved for missing and previously unseen categories.
- Cardinalities are inferred from training data.

### Leakage Prevention

All imputation values, quantile distributions, and categorical vocabularies are fitted using training data only. Validation and test partitions are transformed without refitting.

### Scope

This preprocessing applies to all neural-network models:

- PyTorch MLP
- FT-Transformer
- TabNet

Tree-based baseline models retain their original feature representation and do not use this neural preprocessing pipeline.

### Regression Targets

Regression targets remain in their original units. No target scaling or logarithmic transformation is currently applied.

### Implementation and Verification

Implemented in `src/tabular_benchmark/data/preprocessing.py`.

Verified through the preprocessing test suite and the complete project test suite.

---

## Experimental Protocol

### Dataset Handling

- Use the original benchmark's 23 OpenML datasets and task assignments.
- Limit datasets to 10,000 observations using deterministic sampling when necessary.
- Drop rows containing missing feature or target values, following the original benchmark's policy.
- Preserve the original feature order and metadata.
- Use OpenML's feature metadata to distinguish numerical and categorical features.

### Data Splitting

Use a fixed 70% development partition and 30% held-out test partition.

Split the development partition into:

- 61% training data.
- 9% validation data.

This gives approximately 61/9/30 overall.

Use stratification for classification datasets. The test partition is not accessed during hyperparameter tuning or model selection.

### Random Seeds

- Master seed: 42.
- Validation split seed: 501.
- Hyperparameter search seed: 502.

---

## Model Selection

Use the same external validation objective for all six models:

| Task | Selection metric | Direction |
|---|---|---|
| Classification | Accuracy | Maximize |
| Regression | R² | Maximize |

For FT-Transformer and TabNet, training loss remains the optimization and early-stopping criterion. It is not the hyperparameter-search selection objective.

For PyTorch MLP, training loss is also used for optimization and early stopping.

After selecting hyperparameters, refit the selected model on the complete 70% development partition and evaluate it once on the held-out test partition.

---

## Hyperparameter Optimization

Use random search with 50 trials per dataset and model.

### FT-Transformer

The search space is adapted from Table 1 of Gorishniy et al. (2022), subject to implementation and hardware constraints.

- Tune architecture depth, embedding dimension, dropout rates, FFN expansion, learning rate, and weight decay.
- Keep the number of attention heads fixed at 8.
- Restrict embedding dimensions to multiples of 8.
- Search batch sizes among 64, 128, and 256.
- Do not tune KV compression or learning-rate scheduling because these are not currently exposed by our implementation.

### TabNet

Use a separate random-search space covering:

- Feature and attention dimensions.
- Number of decision steps.
- Relaxation parameter.
- Sparse regularization.
- Momentum.
- Mask type.
- Learning rate and batch sizes.

These ranges are implementation-informed adaptations, not a direct reproduction of a hyperparameter table from the original TabNet paper.

### Tree-Based Baseline Models

The tree-based baseline models are:

- Random Forest
- Gradient Boosting (GBT)
- XGBoost

Preserve the original benchmark's implementations and corresponding hyperparameter search spaces wherever possible.

These models receive the original feature representation rather than the neural-network preprocessing pipeline.

### PyTorch MLP

The original sklearn MLP implementation has been replaced with a custom PyTorch implementation.

The model supports mixed numerical and categorical tabular data:

- Numerical features are processed using the shared neural preprocessing pipeline.
- Categorical features are represented using learned embeddings.
- The resulting representations are concatenated and passed through a feed-forward network.
- Hidden layers use LayerNorm, ReLU activation, and dropout.
- Classification uses a multi-class output head.
- Regression uses a single-output head.

The architecture search covers:

- Number of hidden layers: 1–8.
- Hidden-layer width: 16–1024.
- Dropout: 0–0.5.
- Categorical embedding dimension cap: 4, 8, 16, 32, or 64.

The training search covers:

- Learning rate: log-uniform from 1e-5 to 1e-3.
- Weight decay: zero or log-uniform from 1e-6 to 1e-3.
- Batch size: 64, 128, or 256.

The MLP uses AdamW and task-appropriate loss functions:

- Cross-entropy for classification.
- Mean squared error for regression.

---

## Target Preprocessing

- Classification targets are encoded using a label encoder fitted exclusively on the relevant training partition.
- During final refitting, the target encoder is fitted on the complete development partition.
- The fitted encoding is applied consistently to validation and held-out test targets.
- Regression targets remain unchanged and retain their original units.
- No regression target scaling or logarithmic transformation is currently applied.

---

## Implementation Constraints and Deviations

- Experiments are conducted on an NVIDIA GTX 1650 with 4 GB VRAM.
- FT-Transformer batch-size candidates are restricted to accommodate available GPU memory.
- The current 23-dataset benchmark contains exclusively numerical input features according to the retrieved OpenML metadata. Categorical preprocessing and MLP embeddings are implemented and tested, but categorical inputs are not exercised by these datasets.
- The regression target transformation used in some prior tabular DL research is not implemented in this phase.
- Cross-validation and additional noise/rotation robustness experiments are outside the current tuning stage.
- XGBoost uses CUDA when requested and available; CPU execution remains supported.
- Neural models support automatic device selection, CPU execution, and CUDA execution.

---

## Hyperparameter Search Trial Allocation

- Tree-based baseline models (Random Forest, GBT, XGBoost): 50 randomly sampled configurations per dataset and model, using the original benchmark search spaces.
- PyTorch MLP: 50 configurations per dataset, consisting of the default configuration as trial 1 and 49 randomly sampled configurations.
- New models (FT-Transformer, TabNet): 50 configurations per dataset and model, consisting of the default configuration as trial 1 and 49 randomly sampled configurations.

## Final Benchmark Execution Status

The Phase 2 benchmark execution covered 23 configured datasets and six models, resulting in 138 planned dataset/model combinations.

A total of 136 experiments produced completed result JSON files. The remaining two combinations did not produce completed results:

- **ISOLET / FT-Transformer:** The experiment terminated during hyperparameter tuning with a CUDA out-of-memory error. The failure record reports an attempted allocation of approximately 790 MiB when only approximately 657 MiB of GPU memory was free. The experiment had run for approximately 2.55 hours before termination.
- **superconduct / FT-Transformer:** The experiment was interrupted by a power outage during hyperparameter tuning. The execution log records progress through trial 47, but no completed result JSON was produced.

These two combinations are treated as incomplete experiments, not as unsuccessful model scores. No test score is assigned to either one.

The final result directory contains 136 completed experiment JSON files, and `results/summary.csv` contains 136 corresponding data rows.

A consistency audit checked all 136 experiment records against the CSV summary:

- No duplicate experiment records.
- No invalid JSON files.
- No JSON experiments missing from the CSV.
- No CSV rows missing a corresponding JSON file.
- No mismatches in the recorded metadata or numerical result fields.

The audit establishes consistency between the JSON records and the aggregated CSV. It does not independently validate the scientific correctness of the experiments or establish comparative performance conclusions.

The benchmark execution is therefore documented as 136 completed experiments out of 138 planned combinations. The two incomplete FT-Transformer experiments remain explicitly identified as missing results.
