"""Read-only planning and fit infrastructure for Phase 3 robustness runs.

This module deliberately has no command that starts a fit. The future runner
can consume the validated plan after a separate pilot-readiness review.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import statistics
import tempfile
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
import xgboost
import pytorch_tabnet
from scipy.stats import special_ortho_group
from sklearn.preprocessing import QuantileTransformer
from sklearn.metrics import accuracy_score, r2_score

from tabular_benchmark.experiments.benchmark import load_toml
from tabular_benchmark.training.factory import build_model
from tabular_benchmark.models.baselines import build_baseline_models
from tabular_benchmark.models.mlp import MLPModel
from tabular_benchmark.training.mlp import MLPTrainer
from tabular_benchmark.training.tabnet import TabNetTrainer


ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "results"
FINAL_ROOT = RESULTS / "phase3"
PILOT_ROOT = RESULTS / "phase3_pilot"
DATASET_CONFIG = ROOT / "configs" / "datasets.toml"
BENCHMARK_CONFIG = ROOT / "configs" / "benchmark.toml"
MODELS = ("RandomForest", "GBT", "XGBoost", "MLP", "FT-Transformer", "TabNet")
MODEL_ID = {"FT-Transformer": "ft_transformer", "TabNet": "tabnet"}
UNAVAILABLE = {
    ("isolet", "FT-Transformer"): "missing frozen Phase 2 configuration after CUDA OOM",
    ("superconduct", "FT-Transformer"): "missing frozen Phase 2 configuration after interrupted tuning",
}
NOISE_LEVELS = (0, 5, 10, 20, 50)
NOISE_SEEDS = (42, 7, 13, 21, 99)
ROTATION_SEEDS = tuple(range(10))
ROTATION_MODEL_SEEDS = (42, 7, 13)
ROTATION_QT_CONFIG = {
    "n_quantiles": 1000,
    "output_distribution": "normal",
    "ignore_implicit_zeros": False,
    "subsample": 10000,
    "random_state": 42,
    "copy": True,
}


@dataclass(frozen=True)
class FitSpec:
    experiment: str
    dataset: str
    model: str
    condition: str
    level: int | None
    repetition: int
    model_seed: int
    noise_seed: int | None = None
    rotation_seed: int | None = None
    baseline_fit_id: str | None = None

    @property
    def fit_id(self) -> str:
        raw = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode()).hexdigest()


def enumerate_fits(dataset_registry: dict[str, Any] | None = None) -> tuple[list[FitSpec], dict[str, str]]:
    datasets = dataset_registry or load_toml(DATASET_CONFIG)["datasets"]
    eligible = [(d, m) for d in datasets for m in MODELS if (d, m) not in UNAVAILABLE]
    fits: list[FitSpec] = []
    noise_baselines: dict[tuple[str, str, int], FitSpec] = {}
    rotation_baselines: dict[tuple[str, str, int], FitSpec] = {}
    for dataset, model in eligible:
        for seed in NOISE_SEEDS:
            baseline = FitSpec("noise", dataset, model, "baseline", 0, seed, seed, noise_seed=seed)
            fits.append(baseline)
            noise_baselines[(dataset, model, seed)] = baseline
            for level in NOISE_LEVELS[1:]:
                fits.append(FitSpec("noise", dataset, model, "perturbed", level, seed, seed, noise_seed=seed, baseline_fit_id=baseline.fit_id))
        for seed in ROTATION_MODEL_SEEDS:
            ordinary = FitSpec("rotation", dataset, model, "ordinary_baseline", None, seed, seed)
            gaussian = FitSpec("rotation", dataset, model, "gaussianized_baseline", None, seed, seed)
            fits.extend((ordinary, gaussian))
            rotation_baselines[(dataset, model, seed)] = gaussian
            for rotation_seed in ROTATION_SEEDS:
                fits.append(FitSpec("rotation", dataset, model, "rotated", rotation_seed, seed, seed, rotation_seed=rotation_seed, baseline_fit_id=gaussian.fit_id))
    unavailable = {f"{d}/{m}": why for (d, m), why in UNAVAILABLE.items()}
    expected = {"eligible": len(eligible), "noise": sum(x.experiment == "noise" for x in fits), "rotation": sum(x.experiment == "rotation" for x in fits), "total": len(fits), "unavailable": len(unavailable)}
    if expected != {"eligible": 136, "noise": 3400, "rotation": 4896, "total": 8296, "unavailable": 2}:
        raise ValueError(f"Phase 3 plan differs from approved counts: {expected}")
    return fits, unavailable


def nested_noise(n_train: int, n_test: int, seed: int, max_features: int = 50):
    """Phase 1 sequential RandomState stream; Phase 3 uses nested prefixes."""
    rng = np.random.RandomState(seed)
    train = rng.randn(n_train, max_features)
    test = rng.randn(n_test, max_features)
    return train, test


def nested_noise_three_way(n_train: int, n_val: int, n_test: int, seed: int, max_features: int = 50):
    """Phase 1 train/test stream plus a separate deterministic validation stream."""
    rng = np.random.RandomState(seed)
    train = rng.randn(n_train, max_features)
    test = rng.randn(n_test, max_features)
    val_rng = np.random.RandomState(seed + 1_000_003)
    validation = val_rng.randn(n_val, max_features)
    return train, validation, test


def prepare_experiment_inputs(spec: FitSpec, dataset: Any, split: Any) -> dict[str, Any]:
    """Generate perturbation inputs for one planned fit without training."""
    prepared: dict[str, Any] = {"noise_arrays": None, "rotation": None}
    if spec.experiment == "noise" and spec.condition == "perturbed":
        prepared["noise_arrays"] = nested_noise_three_way(len(split.X_train), len(split.X_val), len(split.X_test), spec.noise_seed)
    elif spec.experiment == "rotation" and spec.condition == "rotated":
        if dataset.categorical_features:
            raise ValueError("Rotation requires numerical-only input features")
        prepared["rotation"] = rotation_matrix(len(dataset.numerical_features), spec.rotation_seed)
    return prepared


def load_phase2_fit_inputs(spec: FitSpec) -> tuple[Any, Any, dict[str, Any]]:
    """Load Phase 2 dataset and its configured deterministic split."""
    from tabular_benchmark.data.loading import load_openml_dataset
    from tabular_benchmark.data.splitting import split_dataset
    config = load_toml(BENCHMARK_CONFIG)
    datasets = load_toml(DATASET_CONFIG)["datasets"]
    dataset = load_openml_dataset(spec.dataset, datasets[spec.dataset], config["data"], config["benchmark"]["master_seed"])
    split = split_dataset(dataset.X, dataset.y, task=datasets[spec.dataset]["task"], test_size=config["split"]["test_size"], validation_fraction=config["tuning"]["validation_fraction"], master_seed=config["benchmark"]["master_seed"], validation_seed=config["tuning"]["validation_split_seed"], classification_stratified=config["split"]["classification_stratified"])
    return dataset, split, prepare_experiment_inputs(spec, dataset, split)


def execute_loaded_single_fit(spec: FitSpec, *, output_dir: Path, results_dir: Path = RESULTS, requested_device: str = "cpu") -> dict[str, Any]:
    dataset, split, prepared = load_phase2_fit_inputs(spec)
    return execute_single_fit(spec, dataset=dataset, split=split, output_dir=output_dir, results_dir=results_dir, requested_device=requested_device, **prepared)


def result_path_for(spec: FitSpec, output_dir: Path) -> Path:
    return output_dir / spec.experiment / spec.dataset / spec.model / f"{spec.fit_id}.json"


def _record_matches_fit(record: dict[str, Any], spec: FitSpec) -> bool:
    expected = {
        "fit_id": spec.fit_id,
        "experiment": spec.experiment,
        "dataset": spec.dataset,
        "model": spec.model,
        "condition": spec.condition,
        "level": spec.level,
        "model_seed": spec.model_seed,
        "noise_seed": spec.noise_seed,
        "rotation_seed": spec.rotation_seed,
        "baseline_fit_id": spec.baseline_fit_id,
        "status": "completed",
    }
    return all(record.get(key) == value for key, value in expected.items())


def run_fit_resumable(
    spec: FitSpec,
    *,
    output_dir: Path,
    results_dir: Path = RESULTS,
    requested_device: str = "cpu",
    executor=None,
) -> dict[str, Any]:
    """Skip a verified completion or execute one fit and preserve its attempt.

    Calls are synchronous. There is no worker pool or scheduler.
    """
    completion_path = result_path_for(spec, output_dir)
    effective_device = phase3_effective_device(spec.model, requested_device)
    if completion_path.exists():
        existing = validate_completed_record(completion_path)
        if not _record_matches_fit(existing, spec):
            raise ValueError(f"Existing result does not match planned fit: {completion_path}")
        frozen = load_frozen_record(spec, results_dir)
        fingerprint = fit_fingerprint(
            fit_spec=spec,
            split_identity="phase2-seeds-42-501",
            frozen_config=frozen["best_config"],
            best_epoch=frozen.get("phase3_best_epoch"),
            preprocessing={"rotation_qt": ROTATION_QT_CONFIG if spec.experiment == "rotation" else None},
            requested_device=requested_device,
            effective_device=effective_device,
        )
        # Older Phase 3 results recorded the requested string (often `auto`)
        # in the effective-device fingerprint. Accept that exact legacy hash
        # for resume compatibility; new results use the resolved device.
        legacy_fingerprint = fit_fingerprint(
            fit_spec=spec,
            split_identity="phase2-seeds-42-501",
            frozen_config=frozen["best_config"],
            best_epoch=frozen.get("phase3_best_epoch"),
            preprocessing={"rotation_qt": ROTATION_QT_CONFIG if spec.experiment == "rotation" else None},
            requested_device=requested_device,
            effective_device=requested_device,
        )
        if existing["fingerprint"] not in {fingerprint, legacy_fingerprint}:
            raise ValueError("execution fingerprint mismatch; retry/reuse is not allowed")
        return {"status": "skipped", "fit_id": spec.fit_id, "score": existing["score"], "path": str(completion_path)}

    call = executor or execute_loaded_single_fit
    attempt_number = 1
    failures_dir = output_dir / "attempts" / spec.fit_id
    if failures_dir.exists():
        attempt_number += len(tuple(failures_dir.glob("*.json")))
    fingerprint = "unavailable-before-fit"
    memory_info = None
    try:
        frozen = load_frozen_record(spec, results_dir)
        fingerprint = fit_fingerprint(
            fit_spec=spec,
            split_identity="phase2-seeds-42-501",
            frozen_config=frozen["best_config"],
            best_epoch=frozen.get("phase3_best_epoch"),
            preprocessing={"rotation_qt": ROTATION_QT_CONFIG if spec.experiment == "rotation" else None},
            requested_device=requested_device,
            effective_device=effective_device,
        )
        if effective_device == "cuda":
            memory_info = gpu_memory_snapshot()
            if not gpu_preflight(requested_device="cuda", free_bytes=memory_info["free_bytes"])["allowed"]:
                raise RuntimeError(
                    "GPU memory preflight failed: at least 2.5 GiB free is required; "
                    f"observed {memory_info['free_bytes']} bytes"
                )
        result = call(spec, output_dir=output_dir, results_dir=results_dir, requested_device=requested_device)
        if not completion_path.exists():
            raise RuntimeError("fit executor returned without saving a completed record")
        persisted = validate_completed_record(completion_path)
        if not _record_matches_fit(persisted, spec):
            raise ValueError("persisted fit does not match requested FitSpec")
        return result
    except (Exception, KeyboardInterrupt) as error:
        append_attempt(
            failures_dir,
            {
                "fit_id": spec.fit_id,
                "fingerprint": "unavailable-before-fit" if "fingerprint" not in locals() else fingerprint,
                "attempt_number": attempt_number,
                "status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                "stage": "fit",
                "error_type": type(error).__name__,
                "error_message": str(error),
                "requested_device": requested_device,
                "effective_device": effective_device,
                "gpu_memory_before_fit": memory_info,
            },
        )
        if isinstance(error, KeyboardInterrupt):
            raise
        raise


def run_fits_sequential(specs: Iterable[FitSpec], **kwargs) -> list[dict[str, Any]]:
    """Run specs in order, one synchronous fit at a time."""
    return [run_fit_resumable(spec, **kwargs) for spec in specs]


def pilot_specs() -> list[FitSpec]:
    """One compact paired pilot per model: 50-noise and one rotation."""
    specs: list[FitSpec] = []
    for model in MODELS:
        # Noise baseline is run once and referenced by its paired 50-feature fit.
        noise_base = FitSpec("noise", "fifa", model, "baseline", 0, 42, 42, noise_seed=42)
        specs.append(noise_base)
        specs.append(FitSpec("noise", "fifa", model, "perturbed", 50, 42, 42, noise_seed=42, baseline_fit_id=noise_base.fit_id))
        # Rotation includes ordinary and Gaussianized baselines, then one matrix.
        specs.append(FitSpec("rotation", "fifa", model, "ordinary_baseline", None, 42, 42))
        gaussian = FitSpec("rotation", "fifa", model, "gaussianized_baseline", None, 42, 42)
        specs.append(gaussian)
        specs.append(FitSpec("rotation", "fifa", model, "rotated", 0, 42, 42, rotation_seed=0, baseline_fit_id=gaussian.fit_id))
    return specs


def run_pilot(*, requested_device: str = "auto", results_dir: Path = RESULTS) -> list[dict[str, Any]]:
    """Preflight FIFA, then run a small sequential pilot only in its own root."""
    from tabular_benchmark.data.loading import load_openml_dataset
    from tabular_benchmark.data.splitting import split_dataset
    datasets = load_toml(DATASET_CONFIG)["datasets"]
    benchmark = load_toml(BENCHMARK_CONFIG)
    loaded = load_openml_dataset("fifa", datasets["fifa"], benchmark["data"], benchmark["benchmark"]["master_seed"])
    split = split_dataset(loaded.X, loaded.y, task=datasets["fifa"]["task"], test_size=benchmark["split"]["test_size"], validation_fraction=benchmark["tuning"]["validation_fraction"], master_seed=benchmark["benchmark"]["master_seed"], validation_seed=benchmark["tuning"]["validation_split_seed"], classification_stratified=benchmark["split"]["classification_stratified"])
    available = set()
    for model in MODELS:
        record = load_frozen_record(FitSpec("pilot", "fifa", model, "preflight", None, 42, 42), results_dir)
        if not record.get("best_config"):
            raise ValueError(f"fifa/{model} has no frozen Phase 2 configuration")
        available.add(("fifa", model))
    pilot_dataset_preflight("fifa", loaded, available)
    specs = pilot_specs()
    results = []
    print(f"Starting FIFA pilot: {len(specs)} fits; output={PILOT_ROOT}", flush=True)
    for index, spec in enumerate(specs, start=1):
        print(f"[{index}/{len(specs)}] {spec.model} {spec.experiment}/{spec.condition} seed={spec.model_seed} level={spec.level}", flush=True)
        prepared = prepare_experiment_inputs(spec, loaded, split)
        def execute_one(current, **kwargs):
            return execute_single_fit(current, dataset=loaded, split=split, **kwargs, **prepared)
        try:
            result = run_fit_resumable(spec, output_dir=PILOT_ROOT, results_dir=results_dir, requested_device=requested_device, executor=execute_one)
            print(f"[{index}/{len(specs)}] {result['status']} score={result.get('score')}", flush=True)
            results.append(result)
        except Exception as exc:
            print(f"[{index}/{len(specs)}] FAILED {type(exc).__name__}: {exc}", flush=True)
            results.append({"fit_id": spec.fit_id, "status": "failed", "error": f"{type(exc).__name__}: {exc}"})
    return results


def run_full_experiment(*, requested_device: str = "auto", results_dir: Path = RESULTS, specs: Iterable[FitSpec] | None = None, executor=None, models: Iterable[str] | None = None) -> dict[str, int]:
    """Sequential, resumable full run. This function is not invoked implicitly."""
    plan = list(enumerate_fits()[0] if specs is None else specs)
    if models is not None:
        selected_models = set(models)
        unknown = selected_models - set(MODELS)
        if unknown or not selected_models:
            raise ValueError(f"models must be a non-empty subset of {MODELS}; invalid={sorted(unknown)}")
        plan = [spec for spec in plan if spec.model in selected_models]
    counts = {"completed": 0, "skipped": 0, "failed": 0}
    total = len(plan)
    print(f"Starting full Phase 3 run: {total} fits; output={FINAL_ROOT}", flush=True)
    for index, spec in enumerate(plan, start=1):
        try:
            result = run_fit_resumable(
                spec,
                output_dir=FINAL_ROOT,
                results_dir=results_dir,
                requested_device=requested_device,
                executor=executor,
            )
            status = result.get("status", "completed")
            if status == "skipped":
                counts["skipped"] += 1
            else:
                counts["completed"] += 1
        except Exception as exc:
            status = "failed"
            counts["failed"] += 1
            print(f"  failure: {type(exc).__name__}: {exc}", flush=True)
        remaining = total - index
        print(
            f"[{index}/{total}] {spec.dataset}/{spec.model} "
            f"{spec.experiment}:{spec.condition} -> {status}; "
            f"completed={counts['completed']} skipped={counts['skipped']} "
            f"failed={counts['failed']} remaining={remaining}",
            flush=True,
        )
    print(
        f"Phase 3 run ended: completed={counts['completed']} "
        f"skipped={counts['skipped']} failed={counts['failed']} remaining=0",
        flush=True,
    )
    return counts


def rotation_matrix(n_features: int, seed: int) -> np.ndarray:
    return special_ortho_group.rvs(n_features, random_state=seed)


def phase3_effective_device(model_name: str, requested_device: str) -> str:
    """Resolve Phase 3's existing device behavior for fingerprints and logs."""
    if requested_device not in {"auto", "cpu", "cuda"}:
        raise ValueError("device must be 'auto', 'cpu', or 'cuda'")
    if model_name in {"RandomForest", "GBT"}:
        return "cpu"
    if model_name == "XGBoost":
        # The current Phase 3 adapter only enables XGBoost CUDA on an explicit
        # request; `auto` follows its existing CPU branch.
        return "cuda" if requested_device == "cuda" else "cpu"
    if requested_device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return requested_device


def gpu_memory_snapshot() -> dict[str, Any]:
    """Return a pre-fit CUDA memory/device snapshot or raise if unavailable."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA execution requested but CUDA is unavailable")
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    return {
        "device_name": torch.cuda.get_device_name(torch.cuda.current_device()),
        "free_bytes": int(free_bytes),
        "total_bytes": int(total_bytes),
    }


def phase1_quantile_transformer() -> QuantileTransformer:
    supported = QuantileTransformer().get_params(deep=False)
    unsupported = set(ROTATION_QT_CONFIG) - set(supported)
    if unsupported:
        raise RuntimeError(f"Installed scikit-learn lacks parameters: {sorted(unsupported)}")
    # scikit-learn 1.9.1 does not expose quantile_method. Do not pass an
    # unsupported keyword; record the installed version with the report.
    return QuantileTransformer(**ROTATION_QT_CONFIG)


def software_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(), "numpy": np.__version__,
        "scikit_learn": sklearn.__version__, "scipy": scipy.__version__,
        "torch": torch.__version__, "xgboost": xgboost.__version__,
        "pytorch_tabnet": importlib.metadata.version("pytorch-tabnet"),
    }


def validate_frozen_configurations(results_dir: Path = RESULTS) -> dict[str, Any]:
    """Validate saved config structure, winning neural epoch and constructability.

    This does not load datasets, fit estimators, train, or tune.
    """
    datasets = load_toml(DATASET_CONFIG)["datasets"]
    task_by_dataset = {name: cfg["task"] for name, cfg in datasets.items()}
    report: dict[str, Any] = {"status": "ok", "checked": 0, "eligible": [], "unavailable": [], "errors": [], "versions": software_versions()}
    for dataset in datasets:
        for model in MODELS:
            key = f"{dataset}/{model}"
            if (dataset, model) in UNAVAILABLE:
                report["unavailable"].append({"key": key, "reason": UNAVAILABLE[(dataset, model)]})
                continue
            path = results_dir / "experiments" / dataset / f"{model}.json"
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
                if record.get("status") != "completed" or not isinstance(record.get("best_config"), dict):
                    raise ValueError("completed record or best_config missing")
                if record.get("dataset") != dataset or record.get("model") != model or record.get("task") != task_by_dataset[dataset]:
                    raise ValueError("record identity mismatch")
                best_epoch = None
                if model in {"MLP", "FT-Transformer", "TabNet"}:
                    tuning = record.get("tuning_result", {})
                    trial_number = record.get("best_trial_number")
                    trials = tuning.get("trials", [])
                    matches = [t for t in trials if t.get("trial_number") == trial_number and t.get("status") == "success"]
                    if len(matches) != 1 or not isinstance(matches[0].get("best_epoch"), int) or matches[0]["best_epoch"] < 1:
                        raise ValueError("winning trial best_epoch unavailable or invalid")
                    best_epoch = matches[0]["best_epoch"]
                    config = record["best_config"]
                    if config != matches[0].get("config"):
                        raise ValueError("top-level best_config differs from winning trial config")
                    if matches[0].get("epochs_trained", best_epoch) < best_epoch:
                        raise ValueError("best_epoch exceeds recorded epochs_trained")
                    if not isinstance(config.get("architecture"), dict) or not isinstance(config.get("training"), dict):
                        raise ValueError("neural architecture/training config malformed")
                    output_dim = len(record.get("dataset_metadata", {}).get("class_names", [])) or 2 if task_by_dataset[dataset] == "classification" else 1
                    if model == "MLP":
                        built = MLPModel(n_cont_features=int(record["dataset_metadata"]["n_features"]), cat_cardinalities=[], task=task_by_dataset[dataset], output_dim=output_dim, architecture=config["architecture"])
                        trainer = MLPTrainer(built, task_by_dataset[dataset], {**config["training"], "max_epochs": best_epoch, "early_stopping": False}, device="cpu")
                        if not callable(getattr(trainer, "fit_fixed_epochs", None)):
                            raise TypeError("MLP fixed-epoch interface unavailable")
                    else:
                        built = build_model(MODEL_ID[model], task_by_dataset[dataset], n_cont_features=int(record["dataset_metadata"]["n_features"]), cat_cardinalities=(), cat_idxs=(), cat_dims=(), output_dim=output_dim, model_config=config, seed=42, device_name="cpu")
                        if model == "TabNet":
                            trainer = TabNetTrainer(built)
                            if not callable(getattr(trainer, "fit", None)) or not callable(getattr(built, "predict", None)):
                                raise TypeError("TabNet fit/predict interface unavailable")
                        else:
                            from tabular_benchmark.training.ft_transformer import FTTransformerTrainer
                            trainer = FTTransformerTrainer(built, task_by_dataset[dataset], {**config["training"], "max_epochs": best_epoch, "early_stopping": False}, device="cpu")
                            if not callable(getattr(trainer, "fit_fixed_epochs", None)):
                                raise TypeError("FT-Transformer fixed-epoch interface unavailable")
                else:
                    if not isinstance(record["best_config"], dict):
                        raise ValueError("tree parameter config malformed")
                    estimators = build_baseline_models(task_by_dataset[dataset], seed=42, n_jobs=1, device="cpu")
                    estimators[model].set_params(**{**record["best_config"], "random_state": 42})
                report["checked"] += 1
                report["eligible"].append({"key": key, "dataset": dataset, "task": task_by_dataset[dataset], "model": model, "best_epoch": best_epoch, "seed_policy": "Phase 3 repetition seed; random_state explicitly overridden for trees" if model in {"RandomForest", "GBT", "XGBoost"} else "Phase 3 repetition seed for initialization", "device_policy": "explicitly supplied at execution; not part of frozen hyperparameters", "config_sha256": hashlib.sha256(json.dumps(record["best_config"], sort_keys=True).encode()).hexdigest(), "trainer_compatibility": "construction and interface inspected; no fit invoked"})
            except Exception as exc:
                report["errors"].append({"key": key, "artifact": str(path), "error": f"{type(exc).__name__}: {exc}"})
    if report["errors"] or report["checked"] != 136:
        report["status"] = "blocked"
    fits, unavailable = enumerate_fits(datasets)
    report["expected_eligible"] = len(datasets) * len(MODELS) - len(unavailable)
    report["expected_unavailable"] = len(unavailable)
    report["fit_counts"] = {"noise": sum(f.experiment == "noise" for f in fits), "rotation": sum(f.experiment == "rotation" for f in fits), "total": len(fits)}
    return report


def pilot_dataset_preflight(dataset_name: str, loaded_dataset: Any, available_config_keys: set[tuple[str, str]]) -> None:
    if dataset_name != "fifa":
        raise ValueError("Approved pilot dataset is fifa")
    if any((dataset_name, model) not in available_config_keys for model in MODELS):
        raise ValueError("fifa lacks one or more frozen model configurations")
    if loaded_dataset.categorical_features:
        raise ValueError("fifa is not numerical-only; stop without substituting")
    if len(loaded_dataset.numerical_features) != loaded_dataset.X.shape[1]:
        raise ValueError("fifa numerical feature metadata does not match loaded features")


def fit_fingerprint(*, fit_spec: FitSpec, split_identity: str, frozen_config: dict[str, Any], best_epoch: int | None, preprocessing: dict[str, Any], requested_device: str, effective_device: str) -> str:
    payload = {"fit": asdict(fit_spec), "split_identity": split_identity, "frozen_config": frozen_config, "best_epoch": best_epoch, "preprocessing": preprocessing, "requested_device": requested_device, "effective_device": effective_device, "versions": software_versions()}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str, separators=(",", ":")).encode()).hexdigest()


def verify_fingerprint(expected: str, candidate: str) -> None:
    if not expected or expected != candidate:
        raise ValueError("execution fingerprint mismatch; retry/reuse is not allowed")


def append_attempt(path: Path, attempt: dict[str, Any]) -> Path:
    required = {"fit_id", "fingerprint", "attempt_number", "status", "stage", "requested_device", "effective_device"}
    missing = required - set(attempt)
    if missing:
        raise ValueError(f"attempt record missing fields: {sorted(missing)}")
    if attempt["status"] not in {"failed", "interrupted", "completed", "not_run"}:
        raise ValueError("invalid attempt status")
    directory = path if path.suffix == "" else path.parent
    directory.mkdir(parents=True, exist_ok=True)
    record = {"attempt_id": str(uuid.uuid4()), "recorded_at": datetime.now(timezone.utc).isoformat(), **attempt}
    dest = directory / f"{record['attempt_id']}.json"
    atomic_create_json(dest, record)
    return dest


def write_completed_immutable(path: Path, record: dict[str, Any]) -> None:
    """Atomically create completed fit file without replacing a valid completion."""
    required = {"fit_id", "fingerprint", "status", "score"}
    if required - set(record) or record.get("status") != "completed":
        raise ValueError("invalid completed result schema")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        existing = validate_completed_record(path)
        if existing["fit_id"] == record["fit_id"] and existing["fingerprint"] == record["fingerprint"]:
            raise FileExistsError("valid completed result already exists; never overwrite")
        raise ValueError("existing result is malformed or belongs to a different execution fingerprint")
    atomic_create_json(path, record)


def atomic_create_json(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temp = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(json.dumps(record, sort_keys=True, indent=2, default=str) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        # Hard link is atomic and fails if destination exists (create-if-absent).
        os.link(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def validate_completed_record(path: Path) -> dict[str, Any]:
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"malformed completed result: {path}") from exc
    if not isinstance(record, dict) or {"fit_id", "fingerprint", "score"} - set(record) or record.get("status") != "completed":
        raise ValueError(f"invalid completed result schema: {path}")
    if not isinstance(record["score"], (int, float)) or not np.isfinite(record["score"]):
        raise ValueError(f"invalid completed score: {path}")
    return record


def completed_result_reusable(path: Path, fit_id: str, fingerprint: str) -> bool:
    record = validate_completed_record(path)
    if record["fit_id"] != fit_id or record["fingerprint"] != fingerprint:
        raise ValueError("completed result identity/fingerprint mismatch")
    return True


def output_root(run_set: str) -> Path:
    if run_set == "pilot":
        return PILOT_ROOT
    if run_set == "final":
        return FINAL_ROOT
    raise ValueError("run_set must be pilot or final")


def assert_output_isolation(path: Path, run_set: str) -> None:
    root = output_root(run_set).resolve()
    target = path.resolve()
    if target != root and root not in target.parents:
        raise ValueError(f"output path escapes {run_set} root")


def gpu_preflight(*, requested_device: str, free_bytes: int | None) -> dict[str, Any]:
    if requested_device == "cpu":
        return {"allowed": True, "reason": "CPU requested", "free_bytes": free_bytes}
    if free_bytes is None or free_bytes < 2_684_354_560:
        return {"allowed": False, "reason": "GPU free-memory preflight below 2.5 GiB or unavailable", "free_bytes": free_bytes}
    return {"allowed": True, "reason": "GPU preflight passed", "free_bytes": free_bytes, "stop_scheduling_below_bytes": 1_073_741_824}


def summarize(values: Iterable[float]) -> dict[str, Any]:
    items = [float(x) for x in values]
    return {"n": len(items), "mean": statistics.mean(items) if items else None, "sample_sd": statistics.stdev(items) if len(items) > 1 else None}


def load_frozen_record(spec: FitSpec, results_dir: Path = RESULTS) -> dict[str, Any]:
    if (spec.dataset, spec.model) in UNAVAILABLE:
        raise ValueError(f"Frozen Phase 2 configuration unavailable: {spec.dataset}/{spec.model}")
    path = results_dir / "experiments" / spec.dataset / f"{spec.model}.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("status") != "completed" or record.get("dataset") != spec.dataset or record.get("model") != spec.model:
        raise ValueError(f"Invalid frozen Phase 2 artifact: {path}")
    if spec.model in {"MLP", "FT-Transformer", "TabNet"}:
        trials = record["tuning_result"]["trials"]
        wins = [t for t in trials if t["trial_number"] == record["best_trial_number"] and t["status"] == "success"]
        if len(wins) != 1 or not wins[0].get("best_epoch"):
            raise ValueError(f"Missing winning best_epoch for {spec.dataset}/{spec.model}")
        if wins[0].get("config") != record.get("best_config"):
            raise ValueError("Winning trial config mismatch")
        record["phase3_best_epoch"] = int(wins[0]["best_epoch"])
    return record


def _prediction(model: Any, model_name: str, task: str, X: Any, device: str) -> np.ndarray:
    if model_name in {"RandomForest", "GBT", "XGBoost", "TabNet"}:
        return np.asarray(model.predict(X))
    model.eval()
    model_device = next(model.parameters()).device
    x_num = None if X[0] is None else torch.as_tensor(X[0], dtype=torch.float32, device=model_device)
    x_cat = None if X[1] is None else torch.as_tensor(X[1], dtype=torch.long, device=model_device)
    with torch.no_grad():
        values = model(x_num, x_cat)
        if task == "classification":
            return values.argmax(dim=1).cpu().numpy()
        return values.reshape(-1).cpu().numpy()


def execute_single_fit(
    spec: FitSpec,
    *,
    dataset: Any,
    split: Any,
    output_dir: Path,
    results_dir: Path = RESULTS,
    requested_device: str = "cpu",
    noise_arrays: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    rotation: np.ndarray | None = None,
) -> dict[str, Any]:
    """Execute and independently persist exactly one Phase 3 fit.

    This function is intentionally not called by the CLI. ``split`` is a
    Phase-2 DatasetSplit object. Callers remain responsible for resource
    supervision before invoking it.
    """
    from tabular_benchmark.data.preprocessing import TabularPreprocessor
    from tabular_benchmark.training.targets import TargetPreprocessor
    from tabular_benchmark.training.mlp import MLPTrainer
    from tabular_benchmark.training.ft_transformer import FTTransformerTrainer

    if (spec.dataset, spec.model) in UNAVAILABLE:
        raise ValueError("Unavailable frozen Phase 2 configuration")
    record = load_frozen_record(spec, results_dir)
    task = record["task"]
    X_train = split.X_train.copy()
    X_val = split.X_val.copy()
    X_test = split.X_test.copy()
    y_train, y_val, y_test = split.y_train, split.y_val, split.y_test
    if spec.experiment == "noise" and spec.condition == "perturbed":
        if noise_arrays is None or spec.level is None:
            raise ValueError("perturbed noise fit requires train/validation/test noise arrays and level")
        n = spec.level
        train_noise, val_noise, test_noise = noise_arrays
        names = [f"__noise_{i}" for i in range(n)]
        X_train = X_train.reset_index(drop=True).join(pd.DataFrame(train_noise[:, :n], columns=names))
        X_val = X_val.reset_index(drop=True).join(pd.DataFrame(val_noise[:, :n], columns=names))
        X_test = X_test.reset_index(drop=True).join(pd.DataFrame(test_noise[:, :n], columns=names))
    external_rotation = spec.experiment == "rotation" and spec.condition in {"gaussianized_baseline", "rotated"}
    if external_rotation:
        if dataset.categorical_features:
            raise ValueError("Rotation requires numerical-only input features")
        qt = phase1_quantile_transformer()
        train_num = qt.fit_transform(X_train[list(dataset.numerical_features)])
        val_num = qt.transform(X_val[list(dataset.numerical_features)])
        test_num = qt.transform(X_test[list(dataset.numerical_features)])
        if spec.condition == "rotated":
            if rotation is None:
                raise ValueError("rotated fit requires its generated matrix")
            train_num, val_num, test_num = train_num @ rotation, val_num @ rotation, test_num @ rotation
        X_train, X_val, X_test = (pd.DataFrame(a, index=x.index, columns=[f"z{i}" for i in range(a.shape[1])]) for a, x in ((train_num, split.X_train), (val_num, split.X_val), (test_num, split.X_test)))
        feature_names = tuple(X_train.columns)
    else:
        feature_names = tuple(dataset.numerical_features) + tuple(dataset.categorical_features)
    if spec.experiment == "noise" and spec.condition == "perturbed":
        feature_names += tuple(f"__noise_{i}" for i in range(spec.level))
    if spec.condition in {"ordinary_baseline", "baseline"} and spec.experiment == "rotation" and spec.model in {"MLP", "FT-Transformer", "TabNet"}:
        pass
    model_seed = spec.model_seed
    config = record["best_config"]
    y_target = TargetPreprocessor(task).fit(np.asarray(pd.concat([y_train, y_val])))
    y_train_t, y_val_t = y_target.transform(np.asarray(y_train)), y_target.transform(np.asarray(y_val))
    y_test_t = y_target.transform(np.asarray(y_test))
    n_classes = y_target.n_classes if task == "classification" else 1
    device = requested_device
    effective_device = phase3_effective_device(spec.model, requested_device)
    gpu_memory_before_fit = None
    if effective_device == "cuda":
        gpu_memory_before_fit = gpu_memory_snapshot()
        if not gpu_preflight(
            requested_device="cuda",
            free_bytes=gpu_memory_before_fit["free_bytes"],
        )["allowed"]:
            raise RuntimeError(
                "GPU memory preflight failed: at least 2.5 GiB free is required; "
                f"observed {gpu_memory_before_fit['free_bytes']} bytes"
            )
    if spec.model in {"RandomForest", "GBT", "XGBoost"}:
        device_name = "cuda" if requested_device == "cuda" else "cpu"
        model = build_baseline_models(task, seed=model_seed, n_jobs=1, device=device_name)[spec.model]
        model.set_params(**{**config, "random_state": model_seed})
        y_dev = y_target.transform(np.asarray(pd.concat([y_train, y_val])))
        model.fit(pd.concat([X_train, X_val]), y_dev)
        predictions = model.predict(X_test)
    elif spec.model == "TabNet":
        if external_rotation:
            dev_x, test_x = np.asarray(pd.concat([X_train, X_val]), dtype=np.float32), np.asarray(X_test, dtype=np.float32)
            cat_idxs, cat_dims = (), ()
        else:
            pre = TabularPreprocessor().fit(pd.concat([X_train, X_val]), numerical_features=tuple(c for c in feature_names if c in dataset.numerical_features or c.startswith("z") or c.startswith("__noise_")), categorical_features=tuple(c for c in feature_names if c in dataset.categorical_features))
            dev = pre.transform_tabnet(pd.concat([X_train, X_val])); test = pre.transform_tabnet(X_test)
            dev_x, test_x, cat_idxs, cat_dims = dev.X, test.X, tuple(dev.cat_idxs), tuple(dev.cat_dims)
        training = {**config["training"], "max_epochs": record["phase3_best_epoch"], "seed": model_seed}
        training.pop("patience", None)
        training.pop("early_stopping", None)
        model = build_model("tabnet", task, n_cont_features=0, cat_cardinalities=(), cat_idxs=cat_idxs, cat_dims=cat_dims, output_dim=n_classes, model_config={"architecture": config["architecture"], "training": training}, seed=model_seed, device_name=device)
        model.fit(dev_x, y_target.transform(np.asarray(pd.concat([y_train, y_val]))))
        predictions = model.predict(test_x)
    else:
        if external_rotation:
            train_num = np.asarray(pd.concat([X_train, X_val]), dtype=np.float32); test_num = np.asarray(X_test, dtype=np.float32)
            train_cat = test_cat = None
            cardinalities = ()
        else:
            pre = TabularPreprocessor().fit(pd.concat([X_train, X_val]), numerical_features=tuple(c for c in feature_names if c in dataset.numerical_features or c.startswith("z") or c.startswith("__noise_")), categorical_features=tuple(c for c in feature_names if c in dataset.categorical_features))
            dev = pre.transform_ft_transformer(pd.concat([X_train, X_val])); test = pre.transform_ft_transformer(X_test)
            train_num = dev.X_cont if dev.X_cont.shape[1] else None; test_num = test.X_cont if test.X_cont.shape[1] else None
            train_cat = dev.X_cat if dev.X_cat.shape[1] else None; test_cat = test.X_cat if test.X_cat.shape[1] else None
            cardinalities = tuple(dev.cat_cardinalities)
        training = {**config["training"], "max_epochs": record["phase3_best_epoch"], "early_stopping": False, "seed": model_seed}
        if spec.model == "MLP":
            model = MLPModel(n_cont_features=0 if train_num is None else train_num.shape[1], cat_cardinalities=cardinalities, task=task, output_dim=n_classes, architecture=config["architecture"])
            trainer = MLPTrainer(model, task, training, device=device)
        else:
            model = build_model("ft_transformer", task, n_cont_features=0 if train_num is None else train_num.shape[1], cat_cardinalities=cardinalities, cat_idxs=(), cat_dims=(), output_dim=n_classes, model_config={"architecture": config["architecture"], "training": training}, seed=model_seed, device_name=device)
            trainer = FTTransformerTrainer(model, task, training, device=device)
        trainer.fit_fixed_epochs(X_train_num=train_num, X_train_cat=train_cat, y_train=y_target.transform(np.asarray(pd.concat([y_train, y_val]))))
        predictions = _prediction(model, spec.model, task, (test_num, test_cat), device)
    score = float(accuracy_score(y_test_t, predictions) if task == "classification" else r2_score(y_test_t, predictions))
    payload = {"fit_id": spec.fit_id, "fingerprint": fit_fingerprint(fit_spec=spec, split_identity="phase2-seeds-42-501", frozen_config=config, best_epoch=record.get("phase3_best_epoch"), preprocessing={"rotation_qt": ROTATION_QT_CONFIG if spec.experiment == "rotation" else None}, requested_device=requested_device, effective_device=effective_device), "status": "completed", "experiment": spec.experiment, "dataset": spec.dataset, "model": spec.model, "condition": spec.condition, "level": spec.level, "model_seed": model_seed, "noise_seed": spec.noise_seed, "rotation_seed": spec.rotation_seed, "baseline_fit_id": spec.baseline_fit_id, "score": score, "metric": "accuracy" if task == "classification" else "r2", "best_epoch": record.get("phase3_best_epoch"), "phase2_best_config": config, "device_requested": requested_device, "device_effective": effective_device, "gpu_memory_before_fit": gpu_memory_before_fit, "completed_at": datetime.now(timezone.utc).isoformat()}
    dest = output_dir / spec.experiment / spec.dataset / spec.model / f"{spec.fit_id}.json"
    write_completed_immutable(dest, payload)
    return payload
