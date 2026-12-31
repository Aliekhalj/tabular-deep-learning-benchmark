
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import tempfile
import tomllib
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from tabular_benchmark.data.loading import load_openml_dataset
from tabular_benchmark.experiments.runner import run_single_experiment


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = PROJECT_ROOT / "configs"

MODELS = (
    "RandomForest",
    "GBT",
    "XGBoost",
    "MLP",
    "FT-Transformer",
    "TabNet",
)

MODEL_CONFIG_FILES = {
    "FT-Transformer": "ft_transformer.toml",
    "TabNet": "tabnet.toml",
}

MODEL_IDENTIFIERS = {
    "RandomForest": "RandomForest",
    "GBT": "GBT",
    "XGBoost": "XGBoost",
    "MLP": "MLP",
    "FT-Transformer": "ft_transformer",
    "TabNet": "tabnet",
}


def load_toml(path: Path) -> dict[str, Any]:
    with path.open("rb") as file:
        return tomllib.load(file)


def json_default(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value).__name__} to JSON")


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        suffix=".tmp",
        delete=False,
    ) as file:
        temporary_path = Path(file.name)
        json.dump(payload, file, indent=2, default=json_default)
        file.write("\n")

    os.replace(temporary_path, path)


def experiment_path(
    results_dir: Path,
    dataset_name: str,
    model_name: str,
) -> Path:
    return results_dir / "experiments" / dataset_name / f"{model_name}.json"


def validate_completed_experiment(
    path: Path,
    *,
    dataset_name: str,
    model_name: str,
    task: str,
) -> dict[str, Any]:
    """Validate a result before the resume path treats it as complete.

    Invalid existing files are reported and left untouched. The runner never
    silently overwrites them; an intentional `--overwrite` remains explicit.
    """
    try:
        with path.open(encoding="utf-8") as file:
            record = json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Existing result is unreadable: {path}: {exc}") from exc
    if not isinstance(record, dict):
        raise ValueError(f"Existing result must be a JSON object: {path}")
    if record.get("status") != "completed":
        raise ValueError(f"Existing result is not completed: {path}")
    if (record.get("dataset"), record.get("model"), record.get("task")) != (
        dataset_name, model_name, task
    ):
        raise ValueError(f"Existing result identity does not match requested slot: {path}")
    score = record.get("test_score")
    if (
        not isinstance(score, (int, float))
        or isinstance(score, bool)
        or not math.isfinite(float(score))
    ):
        raise ValueError(f"Existing completed result has no finite test_score: {path}")
    validation_score = record.get("best_validation_score")
    if (
        not isinstance(validation_score, (int, float))
        or isinstance(validation_score, bool)
        or not math.isfinite(float(validation_score))
    ):
        raise ValueError(f"Existing completed result has no finite best_validation_score: {path}")
    trial_number = record.get("best_trial_number")
    if (
        not isinstance(record.get("selection_metric"), str)
        or not isinstance(trial_number, int)
        or isinstance(trial_number, bool)
    ):
        raise ValueError(f"Existing completed result is missing summary fields: {path}")
    return record


def update_summary(results_dir: Path) -> None:
    experiment_dir = results_dir / "experiments"
    rows: list[dict[str, Any]] = []

    if experiment_dir.exists():
        for path in sorted(experiment_dir.glob("*/*.json")):
            with path.open(encoding="utf-8") as file:
                record = json.load(file)

            rows.append(
                {
                    "dataset": record["dataset"],
                    "task": record["task"],
                    "model": record["model"],
                    "selection_metric": record["selection_metric"],
                    "best_validation_score": record["best_validation_score"],
                    "test_score": record["test_score"],
                    "best_trial_number": record["best_trial_number"],
                    "tuning_duration_seconds": record.get(
                        "tuning_duration_seconds"
                    ),
                    "refit_duration_seconds": record.get(
                        "refit_duration_seconds"
                    ),
                    "total_duration_seconds": record.get(
                        "total_duration_seconds"
                    ),
                    "status": record["status"],
                }
            )

    summary_path = results_dir / "summary.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "dataset",
        "task",
        "model",
        "selection_metric",
        "best_validation_score",
        "test_score",
        "best_trial_number",
        "tuning_duration_seconds",
        "refit_duration_seconds",
        "total_duration_seconds",
        "status",
    ]

    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="",
        dir=summary_path.parent,
        suffix=".tmp",
        delete=False,
    ) as file:
        temporary_path = Path(file.name)
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    os.replace(temporary_path, summary_path)


def run_benchmark(
    *,
    dataset_names: list[str],
    model_names: list[str],
    results_dir: Path,
    overwrite: bool = False,
    device: str = "auto",
    n_jobs: int = -1,
    n_trials: int | None = None,
    max_epochs: int | None = None,
) -> None:
    benchmark_config = load_toml(CONFIG_DIR / "benchmark.toml")
    all_datasets = load_toml(CONFIG_DIR / "datasets.toml")["datasets"]

    benchmark = benchmark_config["benchmark"]
    split_config = benchmark_config["split"]
    tuning_config = benchmark_config["tuning"]
    training_config = benchmark_config["training"]
    data_config = benchmark_config["data"]

    tuning_config = dict(tuning_config)
    training_config = dict(training_config)

    if n_trials is not None:
        tuning_config["n_iter"] = n_trials

    if max_epochs is not None:
        training_config["max_epochs"] = max_epochs

    model_configs = {
        model_name: load_toml(CONFIG_DIR / "models" / filename)
        for model_name, filename in MODEL_CONFIG_FILES.items()
    }

    unknown_datasets = set(dataset_names) - set(all_datasets)
    unknown_models = set(model_names) - set(MODELS)

    if unknown_datasets:
        raise ValueError(f"Unknown datasets: {sorted(unknown_datasets)}")
    if unknown_models:
        raise ValueError(f"Unknown models: {sorted(unknown_models)}")

    results_dir.mkdir(parents=True, exist_ok=True)

    total = len(dataset_names) * len(model_names)
    completed = 0

    logging.info(
        "Starting benchmark: %d datasets × %d models = %d experiments",
        len(dataset_names),
        len(model_names),
        total,
    )

    for dataset_name in dataset_names:
        dataset_config = all_datasets[dataset_name]

        logging.info("Loading dataset: %s", dataset_name)
        dataset = load_openml_dataset(
            name=dataset_name,
            dataset_config=dataset_config,
            data_config=data_config,
            master_seed=benchmark["master_seed"],
        )

        for model_name in model_names:
            completed += 1
            output_path = experiment_path(
                results_dir,
                dataset_name,
                model_name,
            )

            if output_path.exists() and not overwrite:
                validate_completed_experiment(
                    output_path,
                    dataset_name=dataset_name,
                    model_name=model_name,
                    task=dataset_config["task"],
                )
                logging.info(
                    "[%d/%d] Skipping completed experiment: %s / %s",
                    completed,
                    total,
                    dataset_name,
                    model_name,
                )
                continue

            logging.info(
                "[%d/%d] Running: %s / %s",
                completed,
                total,
                dataset_name,
                model_name,
            )

            experiment_start = perf_counter()

            try:
                result = run_single_experiment(
                    dataset=dataset,
                    model_name=MODEL_IDENTIFIERS[model_name],
                    task=dataset_config["task"],
                    split_config=split_config,
                    tuning_config=tuning_config,
                    training_config=training_config,
                    model_config=model_configs.get(model_name),
                    master_seed=benchmark["master_seed"],
                    device=device,
                    n_jobs=n_jobs,
                )

                total_duration_seconds = (
                    perf_counter() - experiment_start
                )

                record = {
                    "status": "completed",
                    "dataset": dataset_name,
                    "task": dataset_config["task"],
                    "model": model_name,
                    "completed_at": datetime.now(timezone.utc).isoformat(),
                    "total_duration_seconds": total_duration_seconds,
                    "dataset_metadata": {
                        "openml_id": dataset.openml_id,
                        "target_name": dataset.target_name,
                        "n_samples": len(dataset.X),
                        "n_features": dataset.X.shape[1],
                        "feature_names": dataset.feature_names,
                        "feature_types": dataset.feature_types,
                    },
                    **asdict(result),
                }

                atomic_write_json(output_path, record)

                failure_path = (
                    results_dir
                    / "failures"
                    / dataset_name
                    / f"{model_name}.json"
                )
                failure_path.unlink(missing_ok=True)

                update_summary(results_dir)

                logging.info(
                    (
                        "Finished %s / %s — validation %.5f, test %.5f "
                        "(tuning %.2fs, refit %.2fs, total %.2fs)"
                    ),
                    dataset_name,
                    model_name,
                    result.best_validation_score,
                    result.test_score,
                    result.tuning_duration_seconds,
                    result.refit_duration_seconds,
                    total_duration_seconds,
                )

            except Exception as error:
                total_duration_seconds = (
                    perf_counter() - experiment_start
                )

                logging.exception(
                    "Experiment failed: %s / %s",
                    dataset_name,
                    model_name,
                )

                failure_path = (
                    results_dir
                    / "failures"
                    / dataset_name
                    / f"{model_name}.json"
                )

                atomic_write_json(
                    failure_path,
                    {
                        "status": "failed",
                        "dataset": dataset_name,
                        "task": dataset_config["task"],
                        "model": model_name,
                        "failed_at": datetime.now(timezone.utc).isoformat(),
                        "total_duration_seconds": total_duration_seconds,
                        "error": repr(error),
                    },
                )

    update_summary(results_dir)
    logging.info("Benchmark run finished. Results: %s", results_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the tabular deep-learning benchmark."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        help="Dataset names. Defaults to all configured datasets.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODELS,
        help="Models to run. Defaults to all six models.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=PROJECT_ROOT / "results",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cpu", "cuda"),
    )
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Rerun experiments even if result files already exist.",
    )
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument(
        "--n-trials",
        type=int,
        default=None,
        help="Override the number of tuning trials per experiment.",
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=None,
        help="Override the maximum training epochs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    configured_datasets = load_toml(
        CONFIG_DIR / "datasets.toml"
    )["datasets"]

    run_benchmark(
        dataset_names=args.datasets or list(configured_datasets),
        model_names=args.models or list(MODELS),
        results_dir=args.results_dir,
        overwrite=args.overwrite,
        device=args.device,
        n_jobs=args.n_jobs,
        n_trials=args.n_trials,
        max_epochs=args.max_epochs,
    )


if __name__ == "__main__":
    main()
