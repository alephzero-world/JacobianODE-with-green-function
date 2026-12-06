"""Compare Green-response errors for the four clean-paper baselines and RMS sJODE."""

from pathlib import Path
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "runs"
RMS_RUN = ARCHIVE / "TS-JODE"
OUT = HERE
STEPS = np.array([1, 5, 10, 20, 50, 100, 200])
RUNS = {
    "JODE": "JODE",
    "sJODE": "sJODE",
    "gJODE": "gJODE",
    "SPIN Stage 1": "SPIN",
}
RMS_NAME = "TS-JODE"
COLORS = {
    "JODE": "#2166ac",
    "sJODE": "#e08214",
    "gJODE": "#1b9e77",
    "SPIN Stage 1": "#b2182b",
    RMS_NAME: "#6a3d9a",
}


def integrate(jacobian_paths: np.ndarray, dt: float) -> np.ndarray:
    """RK4 integrate Phi'=J(t)Phi, linearly interpolating J at half steps."""
    count, _, dim, _ = jacobian_paths.shape
    phi = np.broadcast_to(np.eye(dim), (count, dim, dim)).copy()
    result = []
    for k in range(200):
        left, right = jacobian_paths[:, k], jacobian_paths[:, k + 1]
        midpoint = (left + right) * 0.5
        k1 = left @ phi
        k2 = midpoint @ (phi + 0.5 * dt * k1)
        k3 = midpoint @ (phi + 0.5 * dt * k2)
        k4 = right @ (phi + dt * k3)
        phi += (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        result.append(phi.copy())
    return np.stack(result, axis=1)


def error_at_horizons(true_paths: np.ndarray, pred_paths: np.ndarray,
                      scale: np.ndarray, dt: float) -> np.ndarray:
    truth = integrate(true_paths, dt)
    pred = integrate(pred_paths, dt)
    # Convert both Green matrices to the shared training-range normalized coordinates.
    factor = scale[None, None, :] / scale[None, :, None]
    truth *= factor[:, None, :, :]
    pred *= factor[:, None, :, :]
    rel = np.linalg.norm(pred - truth, axis=(-2, -1)) / np.maximum(
        np.linalg.norm(truth, axis=(-2, -1)), np.finfo(float).tiny
    )
    return rel.mean(axis=0)[STEPS - 1] * 100.0


def load_run(folder: Path):
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    with np.load(folder / "predictions.npz", allow_pickle=False) as arrays:
        true = arrays["jacobian_true"].reshape(8, 1200, 12, 12).copy()
        pred = arrays["jacobian_pred"].reshape(8, 1200, 12, 12).copy()
    return config, true, pred


def main() -> None:
    rms_config = json.loads((RMS_RUN / "config.json").read_text(encoding="utf-8"))
    with np.load(RMS_RUN / "predictions.npz", allow_pickle=False) as arrays:
        ids = arrays["green_origin_trajectory_ids"].astype(int)
        starts = arrays["green_origin_start_indices"].astype(int)
        rms_true = arrays["green_path_jacobian_true"].copy()
        rms_pred = arrays["green_path_jacobian_pred"].copy()
    dt = float(rms_config["dt"])
    scale = np.asarray(rms_config["scaling"]["range"], dtype=np.float64)
    data_hash = rms_config["data_sha256"]
    values = {}
    for name, directory in RUNS.items():
        config, true, pred = load_run(ARCHIVE / directory)
        if config["data_sha256"] != data_hash:
            raise ValueError(f"Dataset hash mismatch for {name}")
        base_scale = np.asarray(config["scaling"].get("range", config["scaling"].get("yScale")))
        if not np.allclose(base_scale, scale, rtol=0, atol=1e-10):
            raise ValueError(f"Coordinate scaling mismatch for {name}")
        true_paths = np.stack([true[i, s:s + 201] for i, s in zip(ids, starts)])
        pred_paths = np.stack([pred[i, s:s + 201] for i, s in zip(ids, starts)])
        # Confirm identical reference Jacobian paths/origins across runs.
        if not np.allclose(true_paths, rms_true, rtol=1e-12, atol=1e-12):
            raise ValueError(f"Reference Jacobian paths differ for {name}")
        values[name] = error_at_horizons(true_paths, pred_paths, scale, dt)
    values[RMS_NAME] = error_at_horizons(rms_true, rms_pred, scale, dt)

    csv_path = OUT / "green_relative_error_ts_jode.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["horizon_steps", *[f"{name}_relative_error_percent" for name in values]])
        for i, step in enumerate(STEPS):
            writer.writerow([int(step), *[float(v[i]) for v in values.values()]])

    fig, ax = plt.subplots(figsize=(10.2, 6.0), constrained_layout=True)
    for name, errors in values.items():
        ax.plot(STEPS, errors, marker="o", markersize=5, linewidth=1.8,
                color=COLORS[name], label=name)
    ax.axhline(100, color="#555555", linestyle="--", linewidth=1,
               label="relative error = 100%")
    ax.set_yscale("log")
    ax.set_xticks([1, 10, 50, 100, 150, 200])
    ax.set_xlim(1, 200)
    ax.set_ylim(0.2, 300)
    ax.set_xlabel("Horizon (steps)")
    ax.set_ylabel("Green-response relative Frobenius error (%)")
    ax.set_title("Lorenz-96 clean-paper benchmark\nGreen-response error at evaluated horizons")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=True, ncol=2)
    fig.text(0.5, -0.015,
             "Markers are evaluated horizons; connecting segments are visual guides only.",
             ha="center", va="top", fontsize=8, color="#555555")
    png = OUT / "green_relative_error_ts_jode.png"
    svg = OUT / "green_relative_error_ts_jode.svg"
    fig.savefig(png, dpi=200, bbox_inches="tight")
    fig.savefig(svg, bbox_inches="tight")
    plt.close(fig)
    print("Values (%):")
    for i, step in enumerate(STEPS):
        print(int(step), *(f"{name}={v[i]:.4f}" for name, v in values.items()))
    print(png)
    print(svg)
    print(csv_path)


if __name__ == "__main__":
    main()
