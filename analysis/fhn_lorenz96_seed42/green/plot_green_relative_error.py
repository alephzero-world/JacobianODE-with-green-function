"""Plot 1–200 step Green-response relative errors for available seed-42 runs."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import expm


HERE = Path(__file__).resolve().parent
ANALYSIS = HERE.parents[1]
HORIZON = 200
SUBSTEPS = 32
STARTS = (100, 500, 900)
KEY_HORIZONS = (1, 5, 10, 100, 200)
MODELS = ("JODE", "sJODE", "gJODE", "SPIN Stage 1", "TS-JODE")
COLORS = {
    "JODE": "#2166ac",
    "sJODE": "#e08214",
    "gJODE": "#1b9e77",
    "SPIN Stage 1": "#b2182b",
    "TS-JODE": "#762a83",
}

BENCHMARKS = {
    "FHN · clean": {
        "dt": 2.1333333333333333 / 100,
        "dim": 2,
        "runs": {
            "TS-JODE": HERE.parent / "fhn00_ts_jode/runs/TS-JODE/predictions.npz",
            "JODE": ANALYSIS / "fhn_seed42_four_models/runs/noise00/JODE/predictions.npz",
            "sJODE": ANALYSIS / "fhn_seed42_four_models/runs/noise00/sJODE/predictions.npz",
            "gJODE": ANALYSIS / "fhn_seed42_four_models/runs/noise00/gJODE/predictions.npz",
            "SPIN Stage 1": ANALYSIS / "fhn_seed42_four_models/runs/noise00/SPIN/predictions.npz",
        },
    },
    "FHN · 5% noise": {
        "dt": 2.1333333333333333 / 100,
        "dim": 2,
        "runs": {
            "JODE": ANALYSIS / "fhn_seed42_four_models/runs/noise05/JODE/predictions.npz",
            "sJODE": ANALYSIS / "fhn_seed42_four_models/runs/noise05/sJODE/predictions.npz",
            "gJODE": ANALYSIS / "fhn_seed42_four_models/runs/noise05/gJODE/predictions.npz",
            "SPIN Stage 1": ANALYSIS / "fhn_seed42_four_models/runs/noise05/SPIN/predictions.npz",
        },
    },
    "Lorenz96 · 12D clean": {
        "dt": 0.017952179880842408,
        "dim": 12,
        "runs": {
            "TS-JODE": HERE.parent / "lorenz96_standard/runs/TS-JODE/predictions.npz",
            "JODE": HERE.parent / "lorenz96_standard/runs/JODE/predictions.npz",
            "sJODE": HERE.parent / "lorenz96_standard/runs/sJODE/predictions.npz",
            "gJODE": HERE.parent / "lorenz96_standard/runs/gJODE/predictions.npz",
            "SPIN Stage 1": HERE.parent / "lorenz96_standard/runs/SPIN/predictions.npz",
        },
    },
}


def load_jacobian_paths(path: Path, dim: int) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        true = data["jacobian_true"]
        pred = data["jacobian_pred"]
    n_trajectories = 8
    if true.size % (n_trajectories * dim * dim):
        raise ValueError(f"Unexpected Jacobian shape in {path}: {true.shape}")
    length = true.size // (n_trajectories * dim * dim)
    true = true.reshape(n_trajectories, length, dim, dim)
    pred = pred.reshape(n_trajectories, length, dim, dim)
    if length < HORIZON + max(STARTS):
        raise ValueError(f"Not enough trajectory points for {HORIZON}-step response: {path}")
    indices = [(trajectory, start) for trajectory in range(n_trajectories) for start in STARTS]
    true_paths = np.stack([true[i, start:start + HORIZON + 1] for i, start in indices])
    pred_paths = np.stack([pred[i, start:start + HORIZON + 1] for i, start in indices])
    return true_paths, pred_paths


def propagate_all(matrices: np.ndarray, dt: float) -> np.ndarray:
    """Midpoint matrix-exponential propagation, saving Phi at every observed step."""
    count, length, dim, _ = matrices.shape
    phi = np.broadcast_to(np.eye(dim), (count, dim, dim)).copy()
    responses = np.empty((length, count, dim, dim), dtype=np.float64)
    responses[0] = phi
    for step in range(length - 1):
        for substep in range(SUBSTEPS):
            alpha = (substep + 0.5) / SUBSTEPS
            jacobian = matrices[:, step] * (1 - alpha) + matrices[:, step + 1] * alpha
            phi = expm(jacobian * (dt / SUBSTEPS)) @ phi
        responses[step + 1] = phi
    return responses


def pooled_relative_error(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    delta = pred[1:] - true[1:]
    numerator = np.linalg.norm(delta.reshape(delta.shape[0], -1), axis=1)
    denominator = np.linalg.norm(true[1:].reshape(true.shape[0] - 1, -1), axis=1)
    return 100 * numerator / denominator


def main() -> None:
    rows: list[dict[str, object]] = []
    curves: dict[str, dict[str, np.ndarray]] = {}
    missing: dict[str, list[str]] = {}

    for benchmark, spec in BENCHMARKS.items():
        available = {model: path for model, path in spec["runs"].items() if path is not None}
        absent = [model for model, path in spec["runs"].items() if path is None or not path.exists()]
        missing[benchmark] = absent
        if not available:
            raise FileNotFoundError(f"No runs found for {benchmark}")
        reference: np.ndarray | None = None
        benchmark_curves: dict[str, np.ndarray] = {}
        for model, path in available.items():
            true_paths, pred_paths = load_jacobian_paths(path, int(spec["dim"]))
            if reference is None:
                reference = propagate_all(true_paths, float(spec["dt"]))
            elif not np.allclose(true_paths, reference_jacobians, rtol=0, atol=0):
                raise ValueError(f"Reference Jacobian paths differ across models in {benchmark}")
            if reference is not None and model == next(iter(available)):
                reference_jacobians = true_paths
            predicted = propagate_all(pred_paths, float(spec["dt"]))
            error = pooled_relative_error(predicted, reference)
            benchmark_curves[model] = error
            for horizon, value in enumerate(error, start=1):
                rows.append({"benchmark": benchmark, "model": model,
                             "horizon_steps": horizon, "relative_error_percent": float(value)})
        curves[benchmark] = benchmark_curves

    csv_path = HERE / "green_relative_error_all_horizons.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.7), sharey=True, constrained_layout=False)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.77, bottom=0.20, wspace=0.14)
    for ax, (benchmark, benchmark_curves) in zip(axes, curves.items()):
        horizons = np.arange(1, HORIZON + 1)
        for model in MODELS:
            if model not in benchmark_curves:
                continue
            values = np.maximum(benchmark_curves[model], 1e-12)
            ax.plot(horizons, values, color=COLORS[model], lw=1.8, label=model)
            key_idx = np.asarray(KEY_HORIZONS) - 1
            ax.scatter(KEY_HORIZONS, values[key_idx], s=20, color=COLORS[model], zorder=3)
        for horizon in (10, 100, 200):
            ax.axvline(horizon, color="#9e9e9e", lw=0.7, ls="--", alpha=0.42, zorder=0)
        ax.set_title(benchmark, fontsize=12, pad=10)
        ax.set_xlim(1, HORIZON)
        ax.set_yscale("log")
        ax.set_xticks((1, 10, 50, 100, 150, 200))
        ax.grid(True, which="both", axis="y", alpha=0.22)
        ax.set_xlabel("Horizon (steps)")
        if missing[benchmark]:
            ax.text(0.98, 0.04, "SPIN Jacobian file not found locally",
                    transform=ax.transAxes, ha="right", va="bottom", fontsize=8,
                    color="#555555")
    axes[0].set_ylabel("Pooled Green-response relative error (%)")
    fig.suptitle("Green-response error across forecast horizons", fontsize=15, y=0.98)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.91),
               ncol=5, frameon=False)
    fig.text(0.5, 0.065,
             "Same clean reference paths · 24 origins per benchmark · pooled Frobenius error · 32 substeps per interval",
             ha="center", fontsize=8.5, color="#444444")
    for suffix in ("png", "svg"):
        fig.savefig(HERE / f"green_relative_error_1_200.{suffix}", dpi=220,
                    bbox_inches="tight")
    plt.close(fig)

    lines = [
        "# Green response 상대오차 핵심 horizon",
        "",
        "공통 참 경로에서 계산한 pooled Frobenius 상대오차(%)다. 각 모델은 seed 42 결과이며, 8개 테스트 궤적에서 시작점 100·500·900을 사용했다.",
        "",
        "| 벤치마크 | 모델 | 1 step | 5 steps | 10 steps | 100 steps | 200 steps |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for benchmark, benchmark_curves in curves.items():
        for model in MODELS:
            if model not in benchmark_curves:
                values = ["—"] * len(KEY_HORIZONS)
            else:
                curve = benchmark_curves[model]
                values = [f"{curve[h - 1]:.3g}%" for h in KEY_HORIZONS]
            lines.append(f"| {benchmark} | {model} | " + " | ".join(values) + " |")
    if any(missing.values()):
        lines += ["", "Lorenz96 SPIN Stage 1은 현재 로컬에서 Jacobian 시계열 파일을 찾지 못해 Green response를 계산하지 못했다. 결과 폴더의 `predictions.npz`가 있으면 같은 스크립트에 경로를 추가해 다시 계산할 수 있다."]
    (HERE / "green_relative_error_key_horizons.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved: {HERE / 'green_relative_error_1_200.png'}")
    print(f"Saved: {HERE / 'green_relative_error_1_200.svg'}")
    print(f"Saved: {csv_path}")
    print(f"Saved: {HERE / 'green_relative_error_key_horizons.md'}")
    for benchmark, models in missing.items():
        if models:
            print(f"Missing {benchmark}: {', '.join(models)}")


if __name__ == "__main__":
    main()
