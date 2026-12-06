"""Compute matched linear Green responses from a completed run's saved Jacobians."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

HORIZONS = (1, 5, 10, 20, 50, 100, 200)


def propagate(path_jacobians, dt):
    """RK4 integrate Phi' = J(t) Phi, linearly interpolating J at half steps."""
    dimension = path_jacobians.shape[-1]
    phi = np.broadcast_to(np.eye(dimension), (len(path_jacobians), dimension, dimension)).copy()
    result = {}
    for step in range(1, max(HORIZONS) + 1):
        left, right = path_jacobians[:, step - 1], path_jacobians[:, step]
        midpoint = (left + right) * 0.5
        k1 = left @ phi
        k2 = midpoint @ (phi + 0.5 * dt * k1)
        k3 = midpoint @ (phi + 0.5 * dt * k2)
        k4 = right @ (phi + dt * k3)
        phi += (dt / 6.) * (k1 + 2 * k2 + 2 * k3 + k4)
        if step in HORIZONS:
            result[step] = phi.copy()
    return result


def analyze(run_directory):
    folder = Path(run_directory).resolve()
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    with np.load(folder / "predictions.npz", allow_pickle=False) as arrays:
        truth = arrays["green_path_jacobian_true"].copy()
        prediction = arrays["green_path_jacobian_pred"].copy()
        trajectory_ids = arrays["green_origin_trajectory_ids"].copy()
    if truth.shape != prediction.shape or truth.ndim != 4 or truth.shape[1] <= max(HORIZONS):
        raise ValueError("Saved dense Green Jacobian paths are missing or incompatible")
    if not np.isfinite(truth).all() or not np.isfinite(prediction).all():
        raise FloatingPointError("Nonfinite Jacobians in saved Green paths")
    dt = float(config["dt"])
    truth_phi, pred_phi = propagate(truth, dt), propagate(prediction, dt)
    ranges = np.asarray(
        config.get("scaling", {}).get("range", config.get("scaling", {}).get("yScale")),
        dtype=np.float64,
    )
    if ranges.shape != (truth.shape[-1],) or not np.isfinite(ranges).all() or (ranges <= 0).any():
        raise ValueError("Training-channel ranges are missing or invalid in the saved run config")
    rows = []
    for step in HORIZONS:
        target = truth_phi[step] * ranges[None, None, :] / ranges[None, :, None]
        estimate = pred_phi[step] * ranges[None, None, :] / ranges[None, :, None]
        delta = estimate - target
        rows.append({
            "step": step,
            "time": step * dt,
            "origins": int(len(target)),
            "mean_green_absolute_entry_error": float(np.abs(delta).mean()),
            "mean_green_relative_frobenius_error": float((
                np.linalg.norm(delta, axis=(-2, -1)) /
                np.maximum(np.linalg.norm(target, axis=(-2, -1)), np.finfo(float).tiny)
            ).mean()),
            "true_mean_frobenius_energy": float((target ** 2).sum(axis=(-2, -1)).mean()),
            "predicted_mean_frobenius_energy": float((estimate ** 2).sum(axis=(-2, -1)).mean()),
        })
    result = {
        "benchmark": config.get("benchmark"),
        "method": config.get("method"),
        "seed": config.get("seed"),
        "dt": dt,
        "green_normalization": "D^-1 Phi D using training-set channel ranges from this run",
        "integration": "RK4 on dPhi/dt=J(t)Phi; linear interpolation of adjacent-grid Jacobians",
        "origins": int(len(trajectory_ids)),
        "origin_selection": "3 uniformly spaced starts per held-out clean trajectory",
        "horizons": rows,
    }
    (folder / "green_metrics.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    with (folder / "green_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        steps = np.asarray([row["step"] for row in rows])
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
        axes[0].plot(steps, [row["mean_green_absolute_entry_error"] for row in rows], "o-")
        axes[0].set(title="Green response absolute error", xlabel="Horizon (steps)", ylabel="Mean absolute entry error")
        axes[1].plot(steps, [row["mean_green_relative_frobenius_error"] for row in rows], "o-", color="#d55e00")
        axes[1].set(title="Green response relative error", xlabel="Horizon (steps)", ylabel="Mean relative Frobenius error")
        for axis in axes:
            axis.grid(True, alpha=.25)
        fig.savefig(folder / "green_response_error.png", dpi=160)
        plt.close(fig)
    except ImportError:
        pass
    print(folder / "green_metrics.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    analyze(parser.parse_args().run_directory)


if __name__ == "__main__":
    main()
