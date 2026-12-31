import json

import numpy as np
import pytest

from tabular_benchmark.experiments.phase3 import (
    FitSpec,
    enumerate_fits,
    nested_noise,
    nested_noise_three_way,
    phase1_quantile_transformer,
    rotation_matrix,
    summarize,
    write_completed_immutable,
    append_attempt,
    completed_result_reusable,
    fit_fingerprint,
    assert_output_isolation,
    gpu_preflight,
    prepare_experiment_inputs,
    run_fit_resumable,
    pilot_specs,
    run_full_experiment,
)


def test_exact_fit_enumeration_and_unavailable_cells():
    fits, unavailable = enumerate_fits()
    assert len(fits) == 8296
    assert sum(f.experiment == "noise" for f in fits) == 3400
    assert sum(f.experiment == "rotation" for f in fits) == 4896
    assert len({f.fit_id for f in fits}) == len(fits)
    assert set(unavailable) == {"isolet/FT-Transformer", "superconduct/FT-Transformer"}
    pairs = [f for f in fits if f.experiment == "noise" and f.condition == "perturbed"]
    by_id = {f.fit_id: f for f in fits}
    assert all(by_id[f.baseline_fit_id].condition == "baseline" for f in pairs)
    assert all((by_id[f.baseline_fit_id].dataset, by_id[f.baseline_fit_id].model, by_id[f.baseline_fit_id].model_seed) == (f.dataset, f.model, f.model_seed) for f in pairs)
    rotated = [f for f in fits if f.condition == "rotated"]
    assert all(by_id[f.baseline_fit_id].condition == "gaussianized_baseline" for f in rotated)
    assert all(by_id[f.baseline_fit_id].model_seed == f.model_seed for f in rotated)


def test_noise_is_deterministic_and_nested_prefixes():
    train, test = nested_noise(9, 4, 42)
    train2, test2 = nested_noise(9, 4, 42)
    assert np.array_equal(train, train2)
    assert np.array_equal(test, test2)
    assert np.array_equal(train[:, :5], train[:, :10][:, :5])
    assert np.array_equal(test[:, :20], test[:, :50][:, :20])
    assert not np.array_equal(train[:4], test)


def test_rotation_matrix_is_reproducible_and_orthogonal():
    a = rotation_matrix(7, 3)
    b = rotation_matrix(7, 3)
    assert np.allclose(a, b)
    assert np.allclose(a.T @ a, np.eye(7), atol=1e-10)


def test_quantile_configuration_supported_and_explicit():
    transformer = phase1_quantile_transformer()
    assert transformer.get_params()["n_quantiles"] == 1000
    assert transformer.get_params()["random_state"] == 42


def test_fit_identity_and_sample_sd():
    a = FitSpec("noise", "fifa", "MLP", "perturbed", 5, 42, 42, noise_seed=42)
    b = FitSpec("noise", "fifa", "MLP", "perturbed", 10, 42, 42, noise_seed=42)
    assert a.fit_id != b.fit_id
    result = summarize([1, 2, 3])
    assert result["n"] == 3
    assert result["mean"] == 2
    assert result["sample_sd"] == 1
    assert summarize([3])["sample_sd"] is None


def test_completed_result_is_never_overwritten(tmp_path):
    path = tmp_path / "fit.json"
    record = {"fit_id": "f", "fingerprint": "fp", "status": "completed", "score": 0.5}
    write_completed_immutable(path, record)
    assert completed_result_reusable(path, "f", "fp")
    with pytest.raises(FileExistsError):
        write_completed_immutable(path, {**record, "score": 0.9})
    assert json.loads(path.read_text())["score"] == 0.5


def test_fingerprint_changes_with_execution_configuration():
    spec = FitSpec("noise", "fifa", "MLP", "perturbed", 5, 42, 42, noise_seed=42)
    kwargs = dict(fit_spec=spec, split_identity="split-a", frozen_config={"x": 1}, best_epoch=10, preprocessing={"q": 1}, requested_device="cuda", effective_device="cuda")
    first = fit_fingerprint(**kwargs)
    assert first != fit_fingerprint(**{**kwargs, "split_identity": "split-b"})
    assert first != fit_fingerprint(**{**kwargs, "best_epoch": 11})
    assert first != fit_fingerprint(**{**kwargs, "effective_device": "cpu"})


def test_attempts_are_immutable_individual_records_and_schema_checked(tmp_path):
    directory = tmp_path / "attempts"
    base = {"fit_id": "f", "fingerprint": "fp", "attempt_number": 1, "status": "failed", "stage": "fit", "requested_device": "cuda", "effective_device": "cuda"}
    first = append_attempt(directory, base)
    second = append_attempt(directory, {**base, "attempt_number": 2})
    assert first != second and len(list(directory.glob("*.json"))) == 2
    with pytest.raises(ValueError):
        append_attempt(directory, {"fit_id": "bad"})


def test_output_root_isolation_and_gpu_preflight():
    with pytest.raises(ValueError):
        assert_output_isolation(__import__("pathlib").Path("results/phase3/fits/a.json"), "pilot")
    assert gpu_preflight(requested_device="cuda", free_bytes=3 * 1024**3)["allowed"]
    assert not gpu_preflight(requested_device="cuda", free_bytes=2 * 1024**3)["allowed"]


def test_enumeration_fails_closed_if_registry_changes():
    from tabular_benchmark.experiments.phase3 import enumerate_fits
    with pytest.raises(ValueError):
        enumerate_fits({"only_one": {}})


def test_single_fit_tree_uses_frozen_config_and_saves(tmp_path, monkeypatch):
    import pandas as pd
    from types import SimpleNamespace
    from tabular_benchmark.experiments import phase3

    class FakeEstimator:
        def set_params(self, **kwargs):
            self.params = kwargs
        def fit(self, X, y):
            self.mean = float(np.mean(y))
        def predict(self, X):
            return np.full(len(X), self.mean)

    estimator = FakeEstimator()
    monkeypatch.setattr(phase3, "load_frozen_record", lambda *a, **k: {"task": "regression", "best_config": {"n_estimators": 3}})
    monkeypatch.setattr(phase3, "build_baseline_models", lambda *a, **k: {"RandomForest": estimator})
    split = SimpleNamespace(
        X_train=pd.DataFrame({"x": [1., 2.]}), X_val=pd.DataFrame({"x": [3.]}), X_test=pd.DataFrame({"x": [4., 5.]}),
        y_train=pd.Series([1., 2.]), y_val=pd.Series([3.]), y_test=pd.Series([4., 5.]),
    )
    data = SimpleNamespace(numerical_features=("x",), categorical_features=())
    spec = FitSpec("noise", "fifa", "RandomForest", "baseline", 0, 42, 42, noise_seed=42)
    result = phase3.execute_single_fit(spec, dataset=data, split=split, output_dir=tmp_path / "phase3", results_dir=tmp_path)
    assert result["status"] == "completed"
    assert estimator.params["random_state"] == 42
    assert (tmp_path / "phase3/noise/fifa/RandomForest" / f"{spec.fit_id}.json").exists()


def test_experiment_input_preparation_noise_and_rotation():
    import pandas as pd
    from types import SimpleNamespace
    split = SimpleNamespace(
        X_train=pd.DataFrame({"a": [0., 1.]}),
        X_val=pd.DataFrame({"a": [2.]}),
        X_test=pd.DataFrame({"a": [3., 4.]}),
    )
    dataset = SimpleNamespace(numerical_features=("a",), categorical_features=())
    noise_spec = FitSpec("noise", "fifa", "MLP", "perturbed", 10, 42, 42, noise_seed=42)
    prepared = prepare_experiment_inputs(noise_spec, dataset, split)
    train_noise, val_noise, test_noise = prepared["noise_arrays"]
    assert (train_noise.shape, val_noise.shape, test_noise.shape) == ((2, 50), (1, 50), (2, 50))
    again = prepare_experiment_inputs(noise_spec, dataset, split)["noise_arrays"]
    assert all(np.array_equal(a, b) for a, b in zip(prepared["noise_arrays"], again))
    expected_train, expected_test = nested_noise(2, 2, 42)
    assert np.array_equal(train_noise, expected_train)
    assert np.array_equal(test_noise, expected_test)
    val_again = nested_noise_three_way(2, 1, 2, 42)[1]
    assert np.array_equal(val_noise, val_again)

    rotation_spec = FitSpec("rotation", "fifa", "GBT", "rotated", 2, 42, 42, rotation_seed=2)
    rotated = prepare_experiment_inputs(rotation_spec, dataset, split)["rotation"]
    assert rotated.shape == (1, 1)
    assert np.allclose(rotated.T @ rotated, np.eye(1))


def test_rotation_preflight_rejects_categorical_data():
    from types import SimpleNamespace
    dataset = SimpleNamespace(numerical_features=("x",), categorical_features=("c",))
    split = object()
    spec = FitSpec("rotation", "fake", "GBT", "rotated", 0, 42, 42, rotation_seed=0)
    with pytest.raises(ValueError, match="numerical-only"):
        prepare_experiment_inputs(spec, dataset, split)


@pytest.mark.parametrize("model_name", ["RandomForest", "GBT", "XGBoost", "MLP", "FT-Transformer", "TabNet"])
@pytest.mark.parametrize("condition", ["ordinary_baseline", "noise", "rotated"])
def test_synthetic_single_fit_integration_all_models_conditions(tmp_path, monkeypatch, model_name, condition):
    """Tiny real model fits on synthetic data; never uses Phase 2 artifacts."""
    import pandas as pd
    from types import SimpleNamespace
    from tabular_benchmark.experiments import phase3

    rng = np.random.RandomState(12)
    X = rng.normal(size=(30, 3))
    y = (X[:, 0] * 0.7 - X[:, 1] + rng.normal(0, 0.1, 30)).astype(np.float32)
    df = pd.DataFrame(X, columns=["a", "b", "c"])
    split = SimpleNamespace(
        X_train=df.iloc[:18].copy(), X_val=df.iloc[18:24].copy(), X_test=df.iloc[24:].copy(),
        y_train=pd.Series(y[:18]), y_val=pd.Series(y[18:24]), y_test=pd.Series(y[24:]),
    )
    dataset = SimpleNamespace(numerical_features=("a", "b", "c"), categorical_features=())
    architecture = {}
    training = {"max_epochs": 1, "early_stopping": False, "batch_size": 8, "learning_rate": 0.001, "weight_decay": 0.0, "patience": 1}
    if model_name == "MLP":
        architecture = {"hidden_dims": (8,), "dropout": 0.0}
    elif model_name == "FT-Transformer":
        architecture = {"n_blocks": 1, "d_block": 8, "attention_n_heads": 2, "attention_dropout": 0.0, "ffn_d_hidden_multiplier": 1.0, "ffn_dropout": 0.0, "ffn_activation": "ReGLU", "residual_dropout": 0.0}
        training["optimizer"] = "AdamW"
    elif model_name == "TabNet":
        architecture = {"n_d": 4, "n_a": 4, "n_steps": 1, "gamma": 1.3, "lambda_sparse": 0.001, "n_independent": 1, "n_shared": 1, "mask_type": "sparsemax"}
        training.update({"optimizer": "Adam", "virtual_batch_size": 4})
    config = ({"architecture": architecture, "training": training} if model_name in {"MLP", "FT-Transformer", "TabNet"} else {"n_estimators": 2, "max_depth": 2})
    monkeypatch.setattr(phase3, "load_frozen_record", lambda *a, **k: {"task": "regression", "best_config": config, "phase3_best_epoch": 1})

    if condition == "ordinary_baseline":
        spec = FitSpec("rotation", "synthetic", model_name, "ordinary_baseline", None, 42, 42)
        prepared = {"noise_arrays": None, "rotation": None}
    elif condition == "noise":
        spec = FitSpec("noise", "synthetic", model_name, "perturbed", 5, 42, 42, noise_seed=42)
        prepared = prepare_experiment_inputs(spec, dataset, split)
    else:
        spec = FitSpec("rotation", "synthetic", model_name, "rotated", 0, 42, 42, rotation_seed=0)
        prepared = prepare_experiment_inputs(spec, dataset, split)

    result = phase3.execute_single_fit(spec, dataset=dataset, split=split, output_dir=tmp_path / "isolated", results_dir=tmp_path, **prepared)
    assert result["status"] == "completed"
    assert np.isfinite(result["score"])
    assert result["dataset"] == "synthetic"


def test_restart_records_failure_then_skips_completed_fit(tmp_path, monkeypatch):
    from tabular_benchmark.experiments import phase3
    spec = FitSpec("noise", "fifa", "RandomForest", "baseline", 0, 42, 42, noise_seed=42)
    frozen = {"n_estimators": 2}
    monkeypatch.setattr(phase3, "load_frozen_record", lambda *a, **k: {"best_config": frozen})
    fingerprint = fit_fingerprint(
        fit_spec=spec, split_identity="phase2-seeds-42-501", frozen_config=frozen,
        best_epoch=None, preprocessing={"rotation_qt": None},
        requested_device="cpu", effective_device="cpu",
    )
    attempts = []
    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt("simulated power loss")
    with pytest.raises(KeyboardInterrupt):
        run_fit_resumable(spec, output_dir=tmp_path, results_dir=tmp_path, executor=interrupted)
    attempt_files = list((tmp_path / "attempts" / spec.fit_id).glob("*.json"))
    assert len(attempt_files) == 1
    attempt_record = json.loads(attempt_files[0].read_text())
    assert attempt_record["status"] == "interrupted"
    assert attempt_record["fingerprint"] == fingerprint

    def resumed(*args, **kwargs):
        payload = {
            "fit_id": spec.fit_id, "fingerprint": fingerprint, "status": "completed",
            "experiment": spec.experiment, "dataset": spec.dataset, "model": spec.model,
            "condition": spec.condition, "level": spec.level, "model_seed": spec.model_seed,
            "noise_seed": spec.noise_seed, "rotation_seed": spec.rotation_seed,
            "baseline_fit_id": spec.baseline_fit_id, "score": 0.25,
        }
        path = phase3.result_path_for(spec, tmp_path)
        phase3.write_completed_immutable(path, payload)
        return payload
    first = run_fit_resumable(spec, output_dir=tmp_path, results_dir=tmp_path, executor=resumed)
    second = run_fit_resumable(spec, output_dir=tmp_path, results_dir=tmp_path, executor=lambda *a, **k: pytest.fail("completed fit was executed again"))
    assert first["score"] == second["score"] == 0.25
    assert second["status"] == "skipped"
    assert len(list((tmp_path / "attempts" / spec.fit_id).glob("*.json"))) == 1


def test_pilot_spec_is_fifa_only_and_has_all_conditions():
    specs = pilot_specs()
    assert len(specs) == 30
    assert {s.dataset for s in specs} == {"fifa"}
    assert {s.model for s in specs} == {"RandomForest", "GBT", "XGBoost", "MLP", "FT-Transformer", "TabNet"}
    assert {s.condition for s in specs} == {"baseline", "perturbed", "ordinary_baseline", "gaussianized_baseline", "rotated"}
    by_id = {s.fit_id: s for s in specs}
    assert all(by_id[s.baseline_fit_id].condition == "baseline" for s in specs if s.condition == "perturbed")
    assert all(by_id[s.baseline_fit_id].condition == "gaussianized_baseline" for s in specs if s.condition == "rotated")


def test_full_runner_is_sequential_counts_status_and_uses_final_root(tmp_path, monkeypatch, capsys):
    from tabular_benchmark.experiments import phase3
    specs = [
        FitSpec("noise", "fifa", "GBT", "baseline", 0, 42, 42, noise_seed=42),
        FitSpec("noise", "fifa", "GBT", "perturbed", 5, 42, 42, noise_seed=42),
        FitSpec("rotation", "fifa", "GBT", "ordinary_baseline", None, 42, 42),
    ]
    calls = []
    statuses = iter(("completed", "skipped", "failed"))
    def fake_resumable(spec, **kwargs):
        calls.append((spec, kwargs["output_dir"]))
        status = next(statuses)
        if status == "failed":
            raise RuntimeError("synthetic failure")
        return {"status": status}
    monkeypatch.setattr(phase3, "run_fit_resumable", fake_resumable)
    counts = run_full_experiment(specs=specs, results_dir=tmp_path)
    output = capsys.readouterr().out
    assert counts == {"completed": 1, "skipped": 1, "failed": 1}
    assert [item[0] for item in calls] == specs
    assert all(item[1] == phase3.FINAL_ROOT for item in calls)
    assert "remaining=2" in output and "remaining=1" in output and "remaining=0" in output


def test_full_runner_can_select_five_model_cohort_without_ft(tmp_path, monkeypatch, capsys):
    from tabular_benchmark.experiments import phase3
    specs = [
        FitSpec("noise", "fifa", model, "baseline", 0, 42, 42, noise_seed=42)
        for model in ("RandomForest", "FT-Transformer", "TabNet")
    ]
    calls = []
    monkeypatch.setattr(
        phase3, "run_fit_resumable",
        lambda spec, **kwargs: calls.append(spec) or {"status": "skipped"},
    )

    counts = run_full_experiment(
        specs=specs, models=("RandomForest", "TabNet"), results_dir=tmp_path
    )
    capsys.readouterr()

    assert [spec.model for spec in calls] == ["RandomForest", "TabNet"]
    assert counts == {"completed": 0, "skipped": 2, "failed": 0}


def test_gpu_preflight_failure_records_actual_fingerprint_and_memory(tmp_path, monkeypatch):
    from tabular_benchmark.experiments import phase3
    spec = FitSpec("noise", "fifa", "MLP", "baseline", 0, 42, 42, noise_seed=42)
    config = {"architecture": {}, "training": {}}
    monkeypatch.setattr(phase3, "load_frozen_record", lambda *a, **k: {"best_config": config, "phase3_best_epoch": 4})
    memory = {"device_name": "test-gpu", "free_bytes": 1024, "total_bytes": 4096}
    monkeypatch.setattr(phase3, "gpu_memory_snapshot", lambda: memory)
    executor = lambda *args, **kwargs: pytest.fail("fit must not launch below memory threshold")

    with pytest.raises(RuntimeError, match="preflight"):
        run_fit_resumable(
            spec, output_dir=tmp_path, results_dir=tmp_path,
            requested_device="cuda", executor=executor,
        )

    attempts = list((tmp_path / "attempts" / spec.fit_id).glob("*.json"))
    assert len(attempts) == 1
    record = json.loads(attempts[0].read_text())
    assert record["fingerprint"] != "unavailable-before-fit"
    assert record["effective_device"] == "cuda"
    assert record["gpu_memory_before_fit"] == memory
