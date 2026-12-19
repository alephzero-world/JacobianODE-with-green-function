"""Recompute the saved FHN GPU pilot's metrics without training or CUDA."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np


EXPERIMENT = Path(__file__).resolve().parent
DATA = EXPERIMENT.parent / "exp05_fhn" / "datasets" / "paper_sampling"
REPORT = EXPERIMENT / "reports" / "2026-11-16_seed42"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_run(folder, data_hash, warmup):
    config = read_json(folder / "config.json")
    metrics = read_json(folder / "metrics.json")
    with (folder / "history.csv").open(newline="", encoding="utf-8") as stream:
        history = list(csv.DictReader(stream))
    best = min(history, key=lambda row: float(row["val_clean_mse"]))
    assert config["data_sha256"] == data_hash
    assert int(history[-1]["step"]) == metrics["optimizer_updates"]
    assert int(history[-1]["bad_checks"]) == config["plateau_patience"]
    assert int(best["step"]) == metrics["best_step"]
    assert float(best["val_clean_mse"]) == metrics["best_validation_clean_mse"]
    assert metrics["stop_reason"] == "validation_plateau"
    assert np.isclose(float(history[-1]["elapsed_seconds"]), metrics["train_seconds"], atol=0.01)

    with np.load(folder / "predictions.npz", allow_pickle=False) as predictions:
        windows = predictions["windows_pred"][:, warmup:] - predictions["windows_true"][:, warmup:]
        rollout = predictions["rollout_pred"][:, warmup:] - predictions["rollout_true"][:, warmup:]
        true_jacobian = predictions["jacobian_true"]
        jacobian_error = predictions["jacobian_pred"] - true_jacobian
        assert windows.shape == (384, 10, 2)
        assert rollout.shape == (8, 100, 2)
        assert jacobian_error.shape == (9608, 2, 2)
        observed = (
            np.mean(windows**2),
            np.mean(rollout**2),
            np.linalg.norm(jacobian_error) / np.linalg.norm(true_jacobian),
        )
    expected = (
        metrics["window_free_mse"],
        metrics["rollout_free_mse"],
        metrics["jacobian_relative_frobenius_error"],
    )
    np.testing.assert_allclose(observed, expected, rtol=1e-12, atol=0)

    with np.load(folder / "best_params.npz", allow_pickle=False) as parameters:
        arrays = [parameters[key] for key in parameters.files]
        assert sum(array.size for array in arrays) == config["parameters"]
        assert all(array.dtype == np.float64 and np.isfinite(array).all() for array in arrays)
    print(f"{folder.parent.name}/{folder.name}: {metrics['optimizer_updates']} updates, metrics verified")


def main():
    manifest = read_json(DATA / "manifest.json")
    for name, file_info in manifest["files"].items():
        assert hashlib.sha256((DATA / name).read_bytes()).hexdigest() == file_info["sha256"], name
    data_hash = manifest["files"]["fhn_noise_00.npz"]["sha256"]
    for version in ("v1", "v2"):
        for model in ("scaled_jacobianode", "spin_stage1"):
            verify_run(REPORT / version / model, data_hash, manifest["warmup"])


if __name__ == "__main__":
    main()
