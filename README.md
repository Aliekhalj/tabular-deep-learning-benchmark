# Modern Tabular Deep Learning Benchmark

This project studies whether modern neural architectures can match tree ensembles on tabular data, and how model performance changes under irrelevant features and orthogonal feature rotations. It is the Phase 2/3 continuation of the [Phase 1 reproduction](https://github.com/Aliekhalj/tabular-benchmark-reproduce). Phase 1 source is not vendored here; its retained decisions and known differences are summarized in `docs/decisions.md` and `docs/phase3_implementation.md`.

## Research questions and phases

1. **Phase 1:** partial reproduction of Grinsztajn et al. (2022), including noise-feature and feature-rotation experiments. See the linked repository for the actual source.
2. **Phase 2:** compare Random Forest, Gradient Boosting Trees (GBT), XGBoost, MLP, FT-Transformer, and TabNet on 23 OpenML datasets. The primary question is whether modern tabular deep learning still underperforms tree-based methods and under what conditions.
3. **Phase 3:** test five models (all above except FT-Transformer) under nested irrelevant-feature injection, random orthogonal rotations, and a separate ordinary-versus-Gaussianized preprocessing comparison. Results are reported per dataset.

## Current completion state

- Phase 2 has **136 completed experiment records out of 138 planned**. ISOLET × FT-Transformer ended in a CUDA out-of-memory failure; superconduct × FT-Transformer was interrupted during tuning. Neither has a usable frozen configuration. They are not silently imputed or included in complete six-model comparisons.
- Phase 2 analysis and plots are available in the tracked `results/analysis_descriptive/` and `results/analysis_statistical/` outputs. Additional A4/A5 outputs may be present locally; see [Artifact availability](#artifact-availability).
- Phase 3 has **7,015 completed five-model fits** (noise and rotation across 23 datasets), plus 19 completed FT-Transformer noise fits from bank_marketing that are excluded from the five-model analysis. Of 8,296 planned fits, **1,262 remain unfinished**, all FT-Transformer: 506 noise fits and 756 rotation/preprocessing fits. The separate 30-fit FIFA pilot is not part of this count. The two unavailable FT-Transformer Phase 2 config cells (ISOLET and superconduct) are excluded from the plan.
- Raw Phase 2/Phase 3 experiment JSONs are excluded from Git. A checksummed archive has been prepared separately on the handoff workstation, but has **not** been uploaded: see [`docs/experiment_archive.md`](docs/experiment_archive.md). A fresh clone needs that archive transferred and extracted before it can validate frozen configurations or resume the existing fit set. The OpenML cache is excluded and may be downloaded again.

## Models and datasets

Phase 2 evaluated six models: scikit-learn Random Forest and GradientBoosting, XGBoost, a project PyTorch MLP, `rtdl_revisiting_models` FT-Transformer, and `pytorch-tabnet` TabNet. Phase 3 results analyzed here cover Random Forest, GBT, XGBoost, MLP, and TabNet only.

The dataset registry is `configs/datasets.toml` and lists 23 OpenML datasets (11 classification and 12 regression). The loader validates expected dataset metadata, removes rows with missing values as configured, and caches OpenML downloads in `data/openml_cache/`. The configured sample limit is 10,000 rows. All selected datasets are numerical in the configured benchmark; categorical preprocessing exists but was not meaningfully evaluated on this cohort.

## Phase 2 methodology

The authoritative settings are `configs/benchmark.toml`, `configs/datasets.toml`, model TOML files, and `docs/decisions.md`.

- A deterministic 70% development / 30% held-out test split is used; classification is stratified. The development portion is split into train and validation using seed 501 for tuning. Master seed is 42 and search seed is 502.
- Each dataset/model slot receives 50 hyperparameter trials. Validation performance selects the configuration; test scores are held out for final evaluation only. Accuracy is used for classification and R² for regression, with higher better.
- The selected model is refit on development data and evaluated on test data. Neural preprocessing is fit on training data only during tuning and the final refit pipeline follows the implementation. Tree and neural models use separate feature preprocessing.
- Experiment loops run sequentially; `n_jobs` controls estimator-level parallelism. The final Phase 2 records include HPO and refit durations, so those durations are not comparable to Phase 3 frozen-config fit durations.

The observed Phase 2 `total_duration_seconds` values include HPO plus refit. They are hardware-specific and are not frozen-fit runtime estimates:

| Model | Records | Mean hours | Median hours |
|---|---:|---:|---:|
| Random Forest | 23 | 0.11 | 0.03 |
| GBT | 23 | 0.17 | 0.06 |
| XGBoost | 23 | 0.06 | 0.05 |
| MLP | 23 | 0.28 | 0.29 |
| FT-Transformer | 21 | 2.38 | 1.59 |
| TabNet | 23 | 1.28 | 1.24 |

## Phase 3 methodology and recovery

The approved plan retains 136 dataset/model combinations; ISOLET/FT-Transformer and superconduct/FT-Transformer are metadata-only unavailable cells because their Phase 2 configurations are missing. The dynamic plan counts 3,400 noise fits and 4,896 rotation/preprocessing fits (8,296 total including all available models). Phase 3 analysis excludes FT-Transformer entirely.

- Noise levels are 0, 5, 10, 20, and 50 added features, with five seeds. Each seed produces one zero-noise baseline reused by all four nested-prefix conditions. A sequential NumPy `RandomState` draws training noise and then test noise; validation noise uses a separate deterministic stream. Model and noise seeds share the same numeric seed but use separate RNG mechanisms.
- Rotation uses ten deterministic orthogonal matrices and three model seeds. It has ordinary Phase 2 preprocessing baselines, Gaussianized unrotated baselines, and rotated conditions. The Phase 1 Gaussian quantile transformer parameters and the installed library version are recorded in result fingerprints.
- Every fit is saved in an independent result file under `results/phase3/`; pilot output is separate at `results/phase3_pilot/`. Valid results are skipped on restart; failed or interrupted fits can be retried and append attempt records. A valid completion is not overwritten.
- Current Phase 3 outputs were produced on the original environment, but the legacy result records say `auto` for effective device. Thus the exact physical device used for each historical fit cannot be reconstructed from those records.

## Install and test

Use Python 3.12 and `uv`. The lockfile pins the complete dependency resolution, including a CUDA 13.2 PyTorch wheel source. A compatible NVIDIA driver/GPU is needed for CUDA execution; CPU execution is supported but can be substantially slower.

```bash
git clone https://github.com/Aliekhalj/tabular-deep-learning-benchmark.git
cd tabular-deep-learning-benchmark
uv sync --locked
uv run pytest -q
```

`uv sync --locked` recreates the environment from `uv.lock`; do not run an unconstrained `uv sync` for a reproduction. If OpenML data is not cached, the first dataset load requires network access.

## Running experiments

### Phase 2

Run the full configured benchmark (this performs tuning and can take days):

```bash
uv run python -m tabular_benchmark.experiments.benchmark
```

The runner stores individual JSON records under `results/experiments/`, failures under `results/failures/`, and rebuilds `results/summary.csv`. Re-running without `--overwrite` skips valid completed results and rejects malformed or mismatched existing records instead of silently treating them as complete. `--overwrite` is destructive to those result slots and should not be used for a resume. To resume, rerun the same command with the same configuration and device choices. The default output path is `results/`.

### Phase 3

Before running, the matching Phase 2 JSON archive must be restored under `results/experiments/`:

```bash
uv run phase3-plan enumerate
uv run phase3-plan validate --report results/phase3_configuration_validation.json
```

The validation command constructs configurations and checks recovered winning neural epochs without fitting. It should report 136 eligible configurations and two unavailable FT-Transformer cells. A pilot is a real 30-fit run and must be launched only when separately authorized:

```bash
uv run phase3-plan pilot --device cpu
```

The full run command uses the five-model analyzed cohort and resumes valid existing records:

```bash
uv run phase3-plan run-full --device auto --models RandomForest GBT XGBoost MLP TabNet
```

This command can execute thousands of fits and is shown for reproduction, not as a recommendation to run on a 4 GB GPU. It writes only to `results/phase3/`; pilot records remain in `results/phase3_pilot/`. Do not omit `--models` unless intentionally scheduling the remaining eligible FT-Transformer fits. FT-Transformer previously OOMed on a 4 GB GTX 1650; a larger GPU may help but does not guarantee compatibility or eliminate other failures. The configured 12-hour timeout is not currently enforced. A GPU free-memory preflight is enforced before new GPU fits, but it is an operational guard rather than an OOM guarantee.

For the historical five-model result set, keep `--device auto`: the older completion fingerprints recorded the requested and effective device as `auto`. Selecting `cpu` or `cuda` changes the execution fingerprint and those historical records will not be accepted as matching completions.

After transferring and extracting the artifact archive, a researcher with a larger CUDA GPU can resume **only** the unfinished FT-Transformer fits with:

```bash
uv run python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0), torch.cuda.mem_get_info())'
uv run phase3-plan run-full --device auto --models FT-Transformer
```

This dynamically plans 1,281 eligible FT-Transformer fits, skips the 19 bank_marketing noise results already present (their historical fingerprints were checked against the current legacy-`auto` reuse rule), and schedules the remaining 1,262. The plan contains neither ISOLET nor superconduct FT-Transformer because their frozen configurations do not exist. Existing completions remain immutable. The runner requires 2.5 GiB free GPU memory before each new GPU fit; confirm the selected GPU and keep the same locked environment when resuming.

## Analysis and plots

Analysis code lives under `src/tabular_benchmark/analysis/`. The principal entry functions are `performance.analyze_results`, `statistical.analyze_results`, `effect_sizes.analyze_results`, `visualization.generate_visualizations`, `phase3.load_completed_phase3` / `build_phase3_analysis` / `write_phase3_analysis`, and `project_plots.generate_project_plots`. They read experiment artifacts or existing derived tables and write derived outputs. The derived tables and plots are intended to be tracked; raw experiment JSONs remain separate.

For example, with the matching raw result archive present, these commands regenerate A2–A5 tables and Phase 2 visualization figures:

```bash
uv run python -c 'from tabular_benchmark.analysis.performance import analyze_results; analyze_results("results")'
uv run python -c 'from tabular_benchmark.analysis.statistical import analyze_results; analyze_results("results")'
uv run python -c 'from tabular_benchmark.analysis.effect_sizes import analyze_results; analyze_results("results")'
uv run python -c 'from tabular_benchmark.analysis.visualization import generate_visualizations; generate_visualizations("results")'
```

The Phase 3 CSVs are regenerated from completed records with:

```bash
uv run python -c 'from pathlib import Path; from tabular_benchmark.analysis.phase3 import load_completed_phase3, build_phase3_analysis, write_phase3_analysis; write_phase3_analysis(build_phase3_analysis(load_completed_phase3(Path("results/phase3"))))'
```

Recreate the combined 16-family report plot set (using current A2–A5/Phase 3 tables; no experiment scores or statistical tests are recomputed) with:

```bash
uv run python -c 'from tabular_benchmark.analysis.project_plots import generate_project_plots; generate_project_plots("results")'
```

This writes 300 dpi PNG and vector PDF files plus `results/plots/README.md`. The Phase 2 `visualization.generate_visualizations` command also remains available for the separate Phase 2-only `results/analysis_visualizations/` output.

## Limitations and hardware

- The dataset collection is selected, not a sample of all tabular data. Claims must be limited to these datasets.
- Each Phase 2 dataset/model comparison is based on one train/dev/test split. Phase 3 adds seed/rotation repetitions, but those do not replace independent datasets.
- A 50-trial tuning budget may favor some model families differently; training/runtime budgets are not equal in wall-clock cost.
- The 4 GB GTX 1650 caused FT-Transformer OOM on ISOLET and bank_marketing in Phase 3. The Phase 2 ISOLET run also failed; superconduct has no completed FT-Transformer config. Those exact fits cannot be resumed without a frozen Phase 2 config.
- Categorical handling is implemented but the selected datasets are numerical-only. Runtime records from Phase 2 include HPO and should not be compared directly to frozen Phase 3 fit time.
- Phase 2 inferential tests use datasets as paired units and are exploratory for this selected cohort. The small dataset counts limit precision; bootstrap intervals are not tests.
- OpenML availability, library/driver compatibility, GPU memory fragmentation, and numerical differences across hardware may affect reproduction. The lockfile pins Python packages, not the NVIDIA driver or physical hardware.

The locally verified environment for the current result set used `uv 0.13.9`, Python 3.12.16, PyTorch 2.15.0+cu132, NVIDIA driver 595.112.07, and an NVIDIA GeForce GTX 1650 with 4 GiB VRAM. This is evidence for that environment only; an RTX 3060 or another GPU/driver combination has not been verified here.

## Artifact availability and handoff

Raw Phase 2 and Phase 3 experiment results are not tracked in Git. The separate archive and verification procedure are documented in [`docs/experiment_archive.md`](docs/experiment_archive.md). It includes `results/experiments/`, `results/failures/`, `results/summary.csv`, `results/phase3/`, and `results/phase3_pilot/`, with a file-level checksum manifest. Never replace raw completed records with summaries. The tracked config files, source, lockfile, tests, analysis outputs, and plots explain and preserve the analysis, but the raw archive is still required to reproduce the completed fits or resume missing FT-Transformer work.
