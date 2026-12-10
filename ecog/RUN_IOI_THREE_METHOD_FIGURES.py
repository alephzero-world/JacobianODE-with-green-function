"""Create the IOI three-method comparison suite, including local Green analysis."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
ARMS = ("jode", "sode", "green_rollout")
LABELS = {"jode": "JODE", "sode": "sJODE", "green_rollout": "Green rollout"}
COLORS = {"jode": "#3366AA", "sode": "#E68613", "green_rollout": "#2A9D8F"}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_history(path: Path) -> dict[str, np.ndarray]:
    data = np.genfromtxt(path, delimiter=",", names=True)
    return {name: np.atleast_1d(data[name]) for name in data.dtype.names}


def validate_input(root: Path) -> tuple[list[int], dict]:
    dataset = read_json(root / "dataset_summary.json")
    if dataset["window_shapes"]["test"] != [12, 125, 16]:
        raise ValueError("Expected 12 x 125 x 16 held-out test windows")
    for arm in ARMS:
        arm_root = root / "seed-42" / arm
        if read_json(arm_root / "status.json")["status"] != "complete":
            raise ValueError(f"Incomplete arm: {arm}")
        for name in ("metrics.json", "history.csv", "predictions.npz", "dynamics.npz", "dynamics_metadata.json"):
            if not (arm_root / name).is_file():
                raise FileNotFoundError(arm_root / name)
    return dataset["channels"], dataset


def prepare_green_inputs(input_root: Path, output: Path, labels: list[str]) -> dict[str, Path]:
    roots = {}
    for interval in dict.fromkeys(labels):
        interval_root = output / "green_inputs" / interval
        mask = np.asarray(labels) == interval
        for arm in ARMS:
            source = input_root / "seed-42" / arm
            destination = interval_root / "seed-42" / arm
            destination.mkdir(parents=True, exist_ok=True)
            with np.load(source / "dynamics.npz") as archive:
                arrays = {}
                for key in archive.files:
                    value = archive[key]
                    if key.startswith("test_") and value.ndim > 0 and value.shape[0] == len(labels):
                        value = value[mask]
                    arrays[key] = value
            np.savez_compressed(destination / "dynamics.npz", **arrays)
            metadata = read_json(source / "dynamics_metadata.json")
            metadata["splits"]["test"] = [item for item, keep in zip(metadata["splits"]["test"], mask, strict=True) if keep]
            write_json(destination / "dynamics_metadata.json", metadata)
        roots[interval] = interval_root
    return roots


def run_green_analysis(interval_roots: dict[str, Path], output: Path) -> dict[str, Path]:
    destinations = {}
    for interval, input_root in interval_roots.items():
        destination = output / "green_response" / interval
        config = {
            "input": {
                "interval_root": str(input_root.resolve()),
                "split": "test",
                "arms": {arm: f"seed-42/{arm}" for arm in ARMS},
            },
            "green": {
                "horizon_seconds": 0.2,
                "start_stride_seconds": 0.1,
                "boundary_margin_seconds": 0.05,
                "window_samples": 125,
                "window_boundary_exclusion_seconds": 0.0,
                "integrator": "expm_midpoint",
                "perturbation_amplitude": 1.0,
                "aggregate": "median",
                "epsilon": 1e-15,
            },
            "coordinates": {"csv_path": None, "required": False},
            "output_root": str(destination),
        }
        config_path = output / f"green_config_{interval}.json"
        write_json(config_path, config)
        subprocess.run(
            [sys.executable, "-u", str(ROOT / "RUN_ECOG_GREEN.py"), "--config", str(config_path), "--output", str(destination)],
            cwd=ROOT,
            check=True,
        )
        destinations[interval] = destination
    return destinations


def interval_labels(metadata: dict) -> list[str]:
    labels = [item["epoch_group"].replace("IOI_", "") for item in metadata["splits"]["test"]]
    if len(labels) != 12 or any(labels.count(label) != 4 for label in set(labels)):
        raise ValueError("Expected three test intervals with four windows each")
    return labels


def plot_learning_curves(histories: dict, output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    for arm in ARMS:
        h = histories[arm]
        axes[0].plot(h["epoch"], h["train_trajectory_loss"], color=COLORS[arm], label=LABELS[arm])
        axes[1].plot(h["epoch"], h["val_raw_mse"], color=COLORS[arm], label=LABELS[arm])
        best = int(np.nanargmin(h["val_raw_mse"]))
        axes[1].scatter(h["epoch"][best], h["val_raw_mse"][best], color=COLORS[arm], s=45, zorder=3)
    axes[0].set(xlabel="Epoch", ylabel="Trajectory loss", title="Training trajectory loss", yscale="log")
    axes[1].set(xlabel="Epoch", ylabel="Validation raw MSE", title="Validation MSE (dot = selected checkpoint)", yscale="log")
    for ax in axes:
        ax.grid(alpha=.2)
        ax.legend(frameon=False)
    fig.suptitle("IOI pooled model: learning curves", fontsize=16)
    fig.savefig(output / "01_learning_curves.png", dpi=220)
    plt.close(fig)


def plot_performance(metrics: dict, interval_mse: dict, output: Path) -> None:
    labels = [LABELS[a] for a in ARMS]
    x = np.arange(len(ARMS))
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    val = np.array([metrics[a]["val_raw_mse"] for a in ARMS])
    test = np.array([metrics[a]["test_raw_mse"] for a in ARMS])
    width = .34
    axes[0, 0].bar(x-width/2, val, width, label="Validation", color="#999999")
    axes[0, 0].bar(x+width/2, test, width, label="Test", color=[COLORS[a] for a in ARMS])
    axes[0, 0].set(title="Held-out raw MSE", ylabel="MSE", xticks=x, xticklabels=labels)
    axes[0, 0].legend(frameon=False)
    scaled = np.array([metrics[a]["test_scaled_mse"] for a in ARMS])
    axes[0, 1].bar(x, scaled, color=[COLORS[a] for a in ARMS])
    axes[0, 1].set(title="Held-out range-scaled MSE", ylabel="Scaled MSE", xticks=x, xticklabels=labels)
    improvement = 100*np.array([metrics[a]["test_improvement_over_zero_j_fraction"] for a in ARMS])
    axes[1, 0].bar(x, improvement, color=[COLORS[a] for a in ARMS])
    axes[1, 0].set(title="Improvement over zero-J baseline", ylabel="Test improvement (%)", xticks=x, xticklabels=labels)
    intervals = sorted(next(iter(interval_mse.values())))
    for arm in ARMS:
        axes[1, 1].plot(intervals, [interval_mse[arm][i] for i in intervals], marker="o", color=COLORS[arm], label=LABELS[arm])
    axes[1, 1].set(title="Test error by independent 2-s interval", xlabel="Held-out interval", ylabel="Raw MSE")
    axes[1, 1].legend(frameon=False)
    for ax in axes.ravel(): ax.grid(alpha=.2, axis="y")
    fig.suptitle("IOI multi-method predictive performance", fontsize=16)
    fig.savefig(output / "02_predictive_performance.png", dpi=220)
    plt.close(fig)


def plot_channel_mse(channels: list[int], channel_mse: dict, output: Path) -> None:
    values = np.vstack([channel_mse[a] for a in ARMS])
    best = np.argmin(values, axis=0)
    fig, axes = plt.subplots(2, 1, figsize=(15, 9), constrained_layout=True)
    x = np.arange(len(channels)); width = .8/len(ARMS)
    for index, arm in enumerate(ARMS):
        offset=(index-(len(ARMS)-1)/2)*width
        axes[0].bar(x+offset, values[index], width, label=LABELS[arm], color=COLORS[arm])
    axes[0].set(title="Held-out test MSE by channel", ylabel="Raw MSE", xticks=x, xticklabels=channels)
    axes[0].legend(frameon=False, ncol=3)
    relative = values / values[0] - 1
    image = axes[1].imshow(100*relative, aspect="auto", cmap="coolwarm", vmin=-40, vmax=40)
    axes[1].set(title="Channel-wise MSE relative to JODE", xlabel="Channel", yticks=np.arange(len(ARMS)), yticklabels=[LABELS[a] for a in ARMS], xticks=x, xticklabels=channels)
    for row in range(len(ARMS)):
        for col in range(len(channels)):
            text = "best" if best[col] == row else f"{100*relative[row,col]:+.0f}%"
            axes[1].text(col, row, text, ha="center", va="center", fontsize=7, color="black")
    fig.colorbar(image, ax=axes[1], label="MSE change vs JODE (%)")
    fig.savefig(output / "03_channelwise_test_mse.png", dpi=220)
    plt.close(fig)


def plot_prediction_example(channels: list[int], predictions: dict, output: Path) -> None:
    true = predictions["jode"]["test_true"][:, -50:, :]
    variance = np.var(true, axis=(0, 1))
    selected = np.argsort(variance)[-4:][::-1]
    time = np.arange(true.shape[1]) / 250.0
    fig, axes = plt.subplots(4, 1, figsize=(14, 11), constrained_layout=True, sharex=True)
    window = 0
    for ax, channel_index in zip(axes, selected, strict=True):
        ax.plot(time, true[window, :, channel_index], color="black", linewidth=2, label="Observed")
        for arm in ARMS:
            ax.plot(time, predictions[arm]["test_pred"][window, -50:, channel_index], color=COLORS[arm], alpha=.85, label=LABELS[arm])
        ax.set(ylabel=f"Ch {channels[channel_index]}")
        ax.grid(alpha=.2)
    axes[0].legend(frameon=False, ncol=4)
    axes[-1].set_xlabel("Time within evaluated 0.2-s forecast horizon (s)")
    fig.suptitle("Representative held-out trajectory: highest-variance channels", fontsize=16)
    fig.savefig(output / "04_prediction_example.png", dpi=220)
    plt.close(fig)


def robust_limits(arrays: list[np.ndarray], symmetric=False):
    joined = np.concatenate([a.ravel() for a in arrays])
    if symmetric:
        bound = np.nanpercentile(np.abs(joined), 99)
        return -bound, bound
    return np.nanpercentile(joined, 1), np.nanpercentile(joined, 99)


def plot_jacobians(channels: list[int], jacobians: dict, output: Path) -> None:
    medians = {arm: np.median(jacobians[arm], axis=(0, 1)) for arm in ARMS}
    limits = robust_limits(list(medians.values()), symmetric=True)
    fig, axes = plt.subplots(2, len(ARMS), figsize=(5*len(ARMS), 10), constrained_layout=True)
    for col, arm in enumerate(ARMS):
        image = axes[0, col].imshow(medians[arm], cmap="coolwarm", vmin=limits[0], vmax=limits[1])
        axes[0, col].set(title=f"{LABELS[arm]}: median physical J", xticks=np.arange(16), yticks=np.arange(16), xticklabels=channels, yticklabels=channels)
        axes[0, col].tick_params(axis="x", rotation=90, labelsize=7); axes[0, col].tick_params(axis="y", labelsize=7)
    fig.colorbar(image, ax=axes[0, :], label="Physical J (1/s)", shrink=.8)
    differences = [(f"{LABELS[arm]} - JODE", medians[arm]-medians["jode"]) for arm in ARMS]
    diff_limits = robust_limits([item[1] for item in differences], symmetric=True)
    for col, (title, matrix) in enumerate(differences):
        image2 = axes[1, col].imshow(matrix, cmap="coolwarm", vmin=diff_limits[0], vmax=diff_limits[1])
        axes[1, col].set(title=title, xticks=np.arange(16), yticks=np.arange(16), xticklabels=channels, yticklabels=channels)
        axes[1, col].tick_params(axis="x", rotation=90, labelsize=7); axes[1, col].tick_params(axis="y", labelsize=7)
    fig.colorbar(image2, ax=axes[1, :], label="Difference in physical J (1/s)", shrink=.8)
    fig.suptitle("Physical Jacobian structure on the held-out source", fontsize=16)
    fig.savefig(output / "05_physical_jacobian_comparison.png", dpi=220)
    plt.close(fig)


def load_matrix(path: Path) -> np.ndarray:
    return np.loadtxt(path, delimiter=",", skiprows=1)[:, 1:]


def plot_green_matrices(channels: list[int], green_roots: dict[str, Path], output: Path) -> dict:
    matrices = {kind: {arm: np.median(np.stack([load_matrix(root / arm / filename) for root in green_roots.values()]), axis=0) for arm in ARMS} for kind, filename in {
        "Induced transition": "transition_delta_matrix.csv",
        "Response energy": "energy_matrix.csv",
    }.items()}
    fig, axes = plt.subplots(2, len(ARMS), figsize=(5*len(ARMS), 10), constrained_layout=True)
    for row, (kind, group) in enumerate(matrices.items()):
        transformed = {arm: (np.sign(value)*np.log10(1+np.abs(value)) if kind == "Induced transition" else np.log10(np.maximum(value, 1e-15))) for arm, value in group.items()}
        limits = robust_limits(list(transformed.values()), symmetric=(kind == "Induced transition"))
        for col, arm in enumerate(ARMS):
            cmap = "coolwarm" if kind == "Induced transition" else "magma"
            image = axes[row, col].imshow(transformed[arm], cmap=cmap, vmin=limits[0], vmax=limits[1])
            axes[row, col].set(title=f"{LABELS[arm]}: {kind}", xlabel="Seed channel", ylabel="Receiver channel", xticks=np.arange(16), yticks=np.arange(16), xticklabels=channels, yticklabels=channels)
            axes[row, col].tick_params(axis="x", rotation=90, labelsize=7); axes[row, col].tick_params(axis="y", labelsize=7)
        fig.colorbar(image, ax=axes[row, :], label=("signed log10(1+|ΔΦ|)" if kind == "Induced transition" else "log10 energy"), shrink=.8)
    fig.suptitle("IOI Green-response matrices: multi-method comparison", fontsize=16)
    fig.savefig(output / "06_green_response_matrices.png", dpi=220)
    plt.close(fig)
    return matrices


def read_metric_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def plot_green_seed_metrics(channels: list[int], green_roots: dict[str, Path], output: Path) -> dict:
    values = {}
    for arm in ARMS:
        by_seed = {}
        for metric in ("total_energy", "spread", "n_eff"):
            interval_values = []
            for root in green_roots.values():
                rows = [row for row in read_metric_csv(root / arm / "metrics_by_start_seed.csv") if row["method"] == "time_varying"]
                interval_values.append([np.median([float(row[metric]) for row in rows if int(row["seed_channel"]) == channel]) for channel in channels])
            by_seed[metric] = np.median(np.asarray(interval_values), axis=0)
        values[arm] = by_seed
    fig, axes = plt.subplots(3, 1, figsize=(15, 12), constrained_layout=True, sharex=True)
    x = np.arange(16); width = .8/len(ARMS)
    specs = (("total_energy", "log10 total energy"), ("spread", "log10 off-diagonal spread"), ("n_eff", "Effective channel count"))
    for ax, (metric, label) in zip(axes, specs, strict=True):
        for index, arm in enumerate(ARMS):
            data = values[arm][metric]
            if metric != "n_eff": data = np.log10(np.maximum(data, 1e-15))
            offset=(index-(len(ARMS)-1)/2)*width
            ax.bar(x+offset, data, width, label=LABELS[arm], color=COLORS[arm])
        ax.set(ylabel=label); ax.grid(alpha=.2, axis="y")
    axes[0].legend(frameon=False, ncol=len(ARMS))
    axes[-1].set(xlabel="Seed channel", xticks=x, xticklabels=channels)
    fig.suptitle("Green-response seed metrics", fontsize=16)
    fig.savefig(output / "07_green_seed_metrics.png", dpi=220)
    plt.close(fig)
    return values


def pairwise_rows(predictions: dict, jacobians: dict, matrices: dict) -> list[dict]:
    rows = []
    for left_index, left in enumerate(ARMS):
        for right in ARMS[left_index+1:]:
            prediction_disagreement = float(np.mean((predictions[left]["test_pred"][:, -50:, :]-predictions[right]["test_pred"][:, -50:, :])**2))
            j_left, j_right = jacobians[left], jacobians[right]
            j_distance = float(np.linalg.norm(j_left-j_right)/max((np.linalg.norm(j_left)+np.linalg.norm(j_right))/2, 1e-15))
            e_left, e_right = matrices["Response energy"][left], matrices["Response energy"][right]
            energy_distance = float(np.linalg.norm(e_left-e_right)/max((np.linalg.norm(e_left)+np.linalg.norm(e_right))/2, 1e-15))
            off = ~np.eye(e_left.shape[0], dtype=bool)
            energy_correlation = float(np.corrcoef(e_left[off], e_right[off])[0, 1])
            rows.append({"method_a": LABELS[left], "method_b": LABELS[right], "prediction_disagreement_mse": prediction_disagreement, "relative_physical_j_distance": j_distance, "relative_energy_matrix_distance": energy_distance, "off_diagonal_energy_correlation": energy_correlation})
    return rows


def plot_difference_dashboard(metrics: dict, pairwise: list[dict], output: Path) -> None:
    labels = [LABELS[arm] for arm in ARMS]
    x = np.arange(len(ARMS))
    test = np.array([metrics[arm]["test_raw_mse"] for arm in ARMS])
    times = np.array([metrics[arm]["training_seconds"] for arm in ARMS])
    pairs = [f"{row['method_a']}\nvs\n{row['method_b']}" for row in pairwise]
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), constrained_layout=True)
    mse_change = 100*(test/test[0]-1)
    axes[0, 0].bar(x, mse_change, color=[COLORS[arm] for arm in ARMS])
    axes[0, 0].axhline(0, color="black", linewidth=1)
    axes[0, 0].set(title="Test MSE relative to JODE", ylabel="Change (%)", xticks=x, xticklabels=labels)
    for i, value in enumerate(mse_change): axes[0, 0].text(i, value + .5, f"{value:+.1f}%", ha="center")
    time_ratio = times/times[0]
    axes[0, 1].bar(x, time_ratio, color=[COLORS[arm] for arm in ARMS])
    axes[0, 1].set(title="Training cost relative to JODE", ylabel="Time ratio", xticks=x, xticklabels=labels)
    for i, value in enumerate(time_ratio): axes[0, 1].text(i, value + .06, f"{value:.2f}×", ha="center")
    pair_x = np.arange(len(pairwise)); width = .36
    j_distance = [row["relative_physical_j_distance"] for row in pairwise]
    energy_distance = [row["relative_energy_matrix_distance"] for row in pairwise]
    axes[1, 0].bar(pair_x-width/2, j_distance, width, label="Physical-J distance", color="#6A4C93")
    axes[1, 0].bar(pair_x+width/2, energy_distance, width, label="Energy-matrix distance", color="#F4A261")
    axes[1, 0].set(title="Pairwise structural distance", ylabel="Relative Frobenius distance", xticks=pair_x, xticklabels=pairs)
    axes[1, 0].legend(frameon=False)
    correlations = [row["off_diagonal_energy_correlation"] for row in pairwise]
    axes[1, 1].bar(pair_x, correlations, color="#777777")
    axes[1, 1].set(title="Off-diagonal Green-energy similarity", ylabel="Pearson correlation", ylim=(0, 1.05), xticks=pair_x, xticklabels=pairs)
    for i, value in enumerate(correlations): axes[1, 1].text(i, value + .025, f"r={value:.3f}", ha="center")
    for ax in axes.ravel(): ax.grid(alpha=.2, axis="y")
    fig.suptitle("What differs among the JacobianODE variants?", fontsize=17)
    fig.savefig(output / "08_method_difference_dashboard.png", dpi=220)
    plt.close(fig)


def write_summary(output: Path, input_root: Path, dataset: dict, metrics: dict, interval_rows: list[dict], pairwise: list[dict], green_values: dict) -> None:
    overall = []
    for arm in ARMS:
        m = metrics[arm]
        overall.append({
            "method": LABELS[arm], "epochs": m["epochs_completed"], "training_seconds": m["training_seconds"],
            "validation_raw_mse": m["val_raw_mse"], "test_raw_mse": m["test_raw_mse"], "test_scaled_mse": m["test_scaled_mse"],
            "test_improvement_over_zero_j_percent": 100*m["test_improvement_over_zero_j_fraction"],
            "median_green_total_energy": float(np.median(green_values[arm]["total_energy"])),
            "median_green_spread": float(np.median(green_values[arm]["spread"])),
            "median_green_n_eff": float(np.median(green_values[arm]["n_eff"])),
        })
    write_rows(output / "overall_method_summary.csv", overall)
    write_rows(output / "interval_test_mse.csv", interval_rows)
    write_rows(output / "pairwise_method_differences.csv", pairwise)
    summary = {"input_root": str(input_root), "design": dataset, "overall": overall, "pairwise": pairwise, "interpretation": "descriptive single split and seed; independent held-out unit is one of three 2-second intervals from IOI_source02"}
    write_json(output / "summary.json", summary)
    lines = ["# IOI multi-method figure suite", "", "All comparisons use seed 42 and the same group-preserving split. The held-out test source contains three independent 2-second intervals (12 nested half-second windows).", "", "## Overall comparison", "", "| Method | Val raw MSE | Test raw MSE | Test scaled MSE | Zero-J improvement | Training time |", "|---|---:|---:|---:|---:|---:|"]
    for row in overall:
        lines.append(f"| {row['method']} | {row['validation_raw_mse']:.3f} | {row['test_raw_mse']:.3f} | {row['test_scaled_mse']:.6f} | {row['test_improvement_over_zero_j_percent']:.2f}% | {row['training_seconds']:.1f} s |")
    best=min(overall,key=lambda row:row["test_raw_mse"])
    lines += ["", "## Interpretation", "", f"- {best['method']} has the lowest held-out test MSE in this single split.", "- These rankings are descriptive: only one split, one seed, and three independent held-out intervals are available.", "- The twelve half-second windows are nested within those three intervals and are not independent replicates.", "", "## Files", "", "Figures 01-08 provide learning, prediction, Jacobian, Green-response, and pairwise structural comparisons. CSV files contain the exact values used in the report."]
    (output / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=ROOT / "analysis/ioi_green_rollout/ioi-panel-main-404144a")
    parser.add_argument("--output-root", type=Path, default=ROOT / "analysis/ioi_three_method_figures_404144a")
    args = parser.parse_args(); input_root = args.input_root.resolve(); output = args.output_root.resolve()
    if output.exists() and any(output.iterdir()): raise FileExistsError(f"Output must be new or empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    channels, dataset = validate_input(input_root)
    metrics = {arm: read_json(input_root / "seed-42" / arm / "metrics.json") for arm in ARMS}
    histories = {arm: load_history(input_root / "seed-42" / arm / "history.csv") for arm in ARMS}
    predictions = {arm: dict(np.load(input_root / "seed-42" / arm / "predictions.npz")) for arm in ARMS}
    dynamics = {arm: dict(np.load(input_root / "seed-42" / arm / "dynamics.npz")) for arm in ARMS}
    metadata = read_json(input_root / "seed-42" / "jode" / "dynamics_metadata.json")
    labels = interval_labels(metadata)
    intervals = list(dict.fromkeys(labels))
    interval_mse = {arm: {interval: float(np.mean(predictions[arm]["test_error"][np.array(labels)==interval, -50:, :]**2)) for interval in intervals} for arm in ARMS}
    interval_rows = [{"interval": interval, **{LABELS[arm]: interval_mse[arm][interval] for arm in ARMS}} for interval in intervals]
    channel_mse = {arm: np.mean(predictions[arm]["test_error"][:, -50:, :]**2, axis=(0, 1)) for arm in ARMS}
    channel_rows = [{"channel": channel, **{LABELS[arm]: float(channel_mse[arm][index]) for arm in ARMS}} for index, channel in enumerate(channels)]
    write_rows(output / "channel_test_mse.csv", channel_rows)
    plot_learning_curves(histories, output)
    plot_performance(metrics, interval_mse, output)
    plot_channel_mse(channels, channel_mse, output)
    plot_prediction_example(channels, predictions, output)
    jacobians = {arm: dynamics[arm]["test_physical_J"] for arm in ARMS}
    plot_jacobians(channels, jacobians, output)
    green_inputs = prepare_green_inputs(input_root, output, labels)
    green_roots = run_green_analysis(green_inputs, output)
    matrices = plot_green_matrices(channels, green_roots, output)
    green_values = plot_green_seed_metrics(channels, green_roots, output)
    pairwise = pairwise_rows(predictions, jacobians, matrices)
    plot_difference_dashboard(metrics, pairwise, output)
    write_summary(output, input_root, dataset, metrics, interval_rows, pairwise, green_values)
    shutil.rmtree(output / "green_inputs")
    print(f"IOI multi-method figures: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
