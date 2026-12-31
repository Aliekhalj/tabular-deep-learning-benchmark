# Phase 3 implementation and handoff notes

## Scope and current artifacts

Phase 3 infrastructure is implemented in `src/tabular_benchmark/experiments/phase3.py` and exposed by `phase3-plan` (`phase3_cli.py`). `analysis/phase3.py` builds dataset-level summaries from completed fit JSONs. The Phase 3 protocol uses the 136 Phase 2 dataset/model cells with frozen configurations. ISOLET/FT-Transformer and superconduct/FT-Transformer remain explicitly unavailable because their Phase 2 tuning results did not produce a usable frozen configuration.

The generated plan is 3,400 noise fits plus 4,896 rotation/preprocessing fits, 8,296 total. The local result set has 7,015 completed analyzed fits for the five-model cohort across all 23 datasets, plus 19 completed FT-Transformer noise fits on bank_marketing that are deliberately excluded from the Phase 3 analysis. The plan therefore has 1,262 unfinished fits, all FT-Transformer (506 noise and 756 rotation/preprocessing). The pilot uses a separate `results/phase3_pilot/` root; final fit results use `results/phase3/`. Raw results are not in Git; their local archive is described in `docs/experiment_archive.md`.

## Data and perturbations

Phase 3 loads datasets and deterministic split settings through the Phase 2 loader and splitter. It does not retune. Noise uses levels 0, 5, 10, 20, and 50; seeds are 42, 7, 13, 21, and 99. Each dataset/model/seed has one zero-noise fit shared by all perturbed levels. A single NumPy `RandomState(seed)` draws the training noise matrix first and the test matrix second. Because Phase 2 has a validation split, validation noise uses an independent deterministic `RandomState(seed + 1_000_003)`. Prefixes of the same generated columns implement nested levels. The model seed equals the numeric noise seed but is applied through model RNGs separately.

Rotation uses ten SciPy special-orthogonal matrices and model seeds 42, 7, and 13. Each dataset/model has three ordinary preprocessing fits, three Gaussianized unrotated fits, and thirty rotated fits. Each rotated fit references its same-seed Gaussianized baseline. The Phase 1 `QuantileTransformer` settings supplied by code are: `n_quantiles=1000`, `output_distribution="normal"`, `ignore_implicit_zeros=False`, `subsample=10000`, `random_state=42`, and `copy=True`. The installed scikit-learn is 1.9.1; its signature does not accept `quantile_method`, so the implementation does not pass that argument. Results and fingerprints include package versions. Phase 1's historical scikit-learn version is not pinned here, so bitwise equivalence across versions is not claimed.

For rotated/Gaussianized fits, the implementation fits the quantile transform on `split.X_train`, transforms train/validation/test, then refits the model on the transformed train plus validation rows. This is the behavior used by the existing Phase 3 results. It should be reported as implemented; the Gaussianization fit sample is smaller than the final model's development refit sample.

## Fit execution and recovery

`run_full_experiment` is sequential and takes one `FitSpec` at a time. `run_fit_resumable` validates an existing completion's identity and fingerprint, then skips it. If no completion exists, it loads the frozen config, computes the fingerprint, optionally applies the GPU memory preflight, and invokes the one-fit executor. Completion writes use an atomic create-if-absent operation; valid completed records are never overwritten. Attempts are separate JSON files. Python-level exceptions and `KeyboardInterrupt` are recorded; a hard power loss may leave no attempt record, but an absent completion is still scheduled again on restart. Identical execution fingerprints are required for retry/reuse, and changing effective device changes the fingerprint for new results.

Pilot and full-run commands write to their own fixed roots. The full CLI supports `--models` so the five-model analyzed cohort can be selected without scheduling FT-Transformer. Completed pilot records are not part of the full plan or analysis loader.

## Resource-policy status

The code enforces one fit at a time and a pre-fit requirement of at least 2.5 GiB free CUDA memory for a new GPU fit. It records a GPU snapshot on newly executed fits. These are safeguards, not an OOM guarantee. The 12-hour timeout in `configs/phase3.toml` is **not enforced**. The separate 1 GiB scheduling threshold is also not independently implemented; the stricter 2.5 GiB per-fit preflight prevents a new GPU fit below that value. An active fit is not killed based on transient memory readings.

Legacy Phase 3 result fingerprints use `auto` as the effective-device string. They remain skippable through the explicit legacy fingerprint check, but the physical device for those historical records cannot be recovered from the result JSON. New runs resolve and record the effective device.

## Validation and commands

`validate_frozen_configurations` checks each available Phase 2 record's identity, best-config/winning-trial consistency, unique winning-trial epoch, config parsing, model construction, and fit/predict interface without fitting. It reports unavailable combinations separately. The current local audit returned 136 checked, two unavailable, and zero errors. `enumerate_fits` derives the plan from the configured registry and asserts the approved counts.

```bash
uv run phase3-plan enumerate
uv run phase3-plan validate --report results/phase3_configuration_validation.json
uv run phase3-plan pilot --device cpu
uv run phase3-plan run-full --device auto --models FT-Transformer
```

The `pilot` command executes its 30 fits. The `run-full` command above is the documented continuation for a CUDA-equipped machine: with the current results and matching environment it skips 19 completed FT-Transformer fits and schedules 1,262 unfinished ones. The archive described in `docs/experiment_archive.md` must be extracted first. ISOLET and superconduct remain absent because no Phase 2 frozen configurations exist for those cells.

## Known constraints

- FT-Transformer OOMed on large Phase 2/3 cases with the 4 GB GTX 1650. A larger GPU may help but does not prove every configuration fits. ISOLET and superconduct Phase 2 frozen configurations are unavailable and cannot be reconstructed by this pipeline.
- Phase 3 training durations are distinct from Phase 2 `summary.csv` durations, which include tuning and final refit.
- The current fit execution path uses fixed Phase 2 configs and winning neural `best_epoch`; it does not retune. Reproducing its exact numerical outputs across GPU models, drivers, or library versions is not guaranteed.
- Phase 3's 23-dataset cohort is selected, and the Phase 3 descriptive summaries do not establish generalization to all tabular datasets.
