"""Compute and plot Green-response relative error at every horizon from 1 to 200."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


RUNS = {
    "JODE": "01_jode_seed42",
    "sJODE": "02_sjode_seed42",
    "gJODE": "03_gjode_seed42",
    "SPIN Stage 1": "04_spin-ode_stage_1_seed42",
}
MAX_HORIZON = 200


def integrate(paths, dt):
    """RK4 integrate Phi'=J(t)Phi with linear interpolation at half steps."""
    count, _, dim, _ = paths.shape
    phi = np.broadcast_to(np.eye(dim), (count, dim, dim)).copy()
    results = []
    for k in range(MAX_HORIZON):
        left, right = paths[:, k], paths[:, k + 1]
        midpoint = (left + right) * 0.5
        k1 = left @ phi
        k2 = midpoint @ (phi + 0.5 * dt * k1)
        k3 = midpoint @ (phi + 0.5 * dt * k2)
        k4 = right @ (phi + dt * k3)
        phi = phi + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        results.append(phi.copy())
    return np.stack(results, axis=1)


def calculate(folder):
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    with np.load(folder / "predictions.npz", allow_pickle=False) as arrays:
        true_j = arrays["green_path_jacobian_true"].copy()
        pred_j = arrays["green_path_jacobian_pred"].copy()
    if true_j.shape != pred_j.shape or true_j.ndim != 4 or true_j.shape[1] < MAX_HORIZON + 1:
        raise ValueError(f"Invalid saved Green Jacobian paths: {folder}")
    if not np.isfinite(true_j[:, : MAX_HORIZON + 1]).all() or not np.isfinite(
        pred_j[:, : MAX_HORIZON + 1]
    ).all():
        raise FloatingPointError(f"Nonfinite Jacobians: {folder}")
    dt = float(config["dt"])
    truth = integrate(true_j[:, : MAX_HORIZON + 1], dt)
    pred = integrate(pred_j[:, : MAX_HORIZON + 1], dt)
    scale = np.asarray(
        config.get("scaling", {}).get("range", config.get("scaling", {}).get("yScale")),
        dtype=np.float64,
    )
    if scale.shape != (true_j.shape[-1],) or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError(f"Missing or invalid training channel scales: {folder}")
    factor = scale[None, None, :] / scale[None, :, None]
    truth *= factor[:, None, :, :]
    pred *= factor[:, None, :, :]
    delta = pred - truth
    numer = np.linalg.norm(delta, axis=(-2, -1))
    denom = np.maximum(np.linalg.norm(truth, axis=(-2, -1)), np.finfo(float).tiny)
    return {
        "dt": dt,
        "origins": int(true_j.shape[0]),
        "relative_error": (numer / denom).mean(axis=0),
        "absolute_entry_error": np.abs(delta).mean(axis=(0, 2, 3)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Directory containing the four model result folders")
    parser.add_argument("output", type=Path, help="Output directory for the CSV and plot")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    values = {name: calculate(args.results / folder) for name, folder in RUNS.items()}
    dt_values = {item["dt"] for item in values.values()}
    origin_values = {item["origins"] for item in values.values()}
    if len(dt_values) != 1 or len(origin_values) != 1:
        raise ValueError("Models do not share the same dt and Green origins")

    csv_path = args.output / "green_relative_error_all_steps.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        fields = ["step", "time"]
        fields += [f"{name}_relative_frobenius_error" for name in RUNS]
        fields += [f"{name}_absolute_entry_error" for name in RUNS]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for k in range(MAX_HORIZON):
            row = {"step": k + 1, "time": (k + 1) * next(iter(dt_values))}
            for name, item in values.items():
                row[f"{name}_relative_frobenius_error"] = item["relative_error"][k]
                row[f"{name}_absolute_entry_error"] = item["absolute_entry_error"][k]
            writer.writerow(row)

    steps = np.arange(1, MAX_HORIZON + 1)
    fig, ax = plt.subplots(figsize=(9.2, 5.6), constrained_layout=True)
    colors = {"JODE": "#0072B2", "sJODE": "#E69F00", "gJODE": "#009E73", "SPIN Stage 1": "#CC79A7"}
    for name, item in values.items():
        ax.plot(steps, item["relative_error"], label=name, color=colors[name], linewidth=2)
    ax.axhline(1.0, color="#555555", linestyle="--", linewidth=1, label="relative error = 1")
    ax.set_yscale("log")
    ax.set_xlim(1, MAX_HORIZON)
    ax.set_xlabel("Horizon (steps)")
    ax.set_ylabel("Mean relative Frobenius error")
    ax.set_title("Lorenz-96 12D, measured 19.55:1 timescale ratio\nGreen response error across all horizons (24 common origins)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=True)
    plot_path = args.output / "green_relative_error_all_steps.png"
    fig.savefig(plot_path, dpi=180)
    plt.close(fig)
    print(plot_path)
    print(csv_path)


if __name__ == "__main__":
    main()
