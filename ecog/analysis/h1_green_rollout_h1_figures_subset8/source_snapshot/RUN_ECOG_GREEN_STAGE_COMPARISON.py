"""Compare REM versus NREM Green-response results at the interval level.

Input is the output of RUN_ECOG_GREEN_SUBSET_8.py.  Each interval is one
independent unit: multiple Green start points inside an interval are reduced to
their median before any stage comparison.  This avoids pseudoreplication.

The default design has four REM and four NREM intervals.  Exact label
permutation p-values are therefore descriptive only: there are just 70 possible
4-versus-4 allocations, limited power, and many channel/matrix comparisons.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path
from typing import Iterable

import numpy as np


ROOT = Path(__file__).resolve().parent
EXPECTED = {
    "REM": ("REM_interval01", "REM_interval02", "REM_interval03", "REM_interval18"),
    "NREM": ("NREM_interval01", "NREM_interval02", "NREM_interval03", "NREM_interval04"),
}
ARMS = ("jode", "sjode")
METRICS = ("total_energy", "spread", "n_eff")


def read_matrix(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.reader(stream))
    if len(rows) < 2 or rows[0][0] != "receiver\\seed":
        raise ValueError(f"Unexpected matrix CSV: {path}")
    channels = np.asarray([int(value) for value in rows[0][1:]], dtype=int)
    receivers = np.asarray([int(row[0]) for row in rows[1:]], dtype=int)
    matrix = np.asarray([[float(value) for value in row[1:]] for row in rows[1:]], dtype=float)
    if not np.array_equal(channels, receivers) or matrix.shape != (len(channels), len(channels)):
        raise ValueError(f"Channel ordering or shape mismatch: {path}")
    return channels, matrix


def read_interval_metrics(path: Path, channels: np.ndarray) -> dict[str, np.ndarray]:
    """Reduce within-interval Green start points to a channel-wise median."""
    rows: list[dict[str, str]]
    with path.open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if row["method"] == "time_varying"]
    if not rows:
        raise ValueError(f"No time-varying Green metrics in {path}")
    result: dict[str, np.ndarray] = {}
    for metric in METRICS:
        values = np.full((len(channels),), np.nan)
        for index, channel in enumerate(channels):
            channel_values = [float(row[metric]) for row in rows if int(row["seed_channel"]) == int(channel)]
            if not channel_values:
                raise ValueError(f"{path}: absent seed channel {channel}")
            values[index] = np.nanmedian(channel_values)
        result[metric] = values
    return result


def exact_permutation_p(rem: np.ndarray, nrem: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two-sided exact p for REM minus NREM mean difference, per final axis."""
    rem = np.asarray(rem, float)
    nrem = np.asarray(nrem, float)
    if rem.shape[0] != nrem.shape[0]:
        raise ValueError("Exact balanced permutation test requires equal stage sample counts")
    observed = np.nanmean(rem, axis=0) - np.nanmean(nrem, axis=0)
    pooled = np.concatenate((rem, nrem), axis=0)
    n_group = len(rem)
    count = np.zeros_like(observed, dtype=int)
    valid = np.isfinite(observed)
    total = 0
    for selected in itertools.combinations(range(len(pooled)), n_group):
        selected = np.asarray(selected)
        other = np.setdiff1d(np.arange(len(pooled)), selected, assume_unique=True)
        statistic = np.nanmean(pooled[selected], axis=0) - np.nanmean(pooled[other], axis=0)
        count += valid & np.isfinite(statistic) & (np.abs(statistic) >= np.abs(observed) - 1e-14)
        total += 1
    p_value = np.full_like(observed, np.nan, dtype=float)
    p_value[valid] = count[valid] / total
    return observed, p_value


def cliffs_delta(rem: np.ndarray, nrem: np.ndarray) -> np.ndarray:
    """Probability-of-superiority effect size in [-1, 1], per final axis."""
    comparisons = rem[:, None, ...] - nrem[None, :, ...]
    return np.nanmean(np.sign(comparisons), axis=(0, 1))


def bh_fdr(p_values: np.ndarray) -> np.ndarray:
    flat = np.asarray(p_values, float).ravel()
    valid = np.isfinite(flat)
    adjusted = np.full_like(flat, np.nan)
    values = flat[valid]
    order = np.argsort(values)
    ranks = np.arange(1, len(values) + 1)
    sorted_adjusted = values[order] * len(values) / ranks
    sorted_adjusted = np.minimum.accumulate(sorted_adjusted[::-1])[::-1]
    restored = np.empty_like(values)
    restored[order] = np.minimum(sorted_adjusted, 1.0)
    adjusted[valid] = restored
    return adjusted.reshape(p_values.shape)


def matrix_figure(output: Path, channels: np.ndarray, arm: str, label: str, rem: np.ndarray, nrem: np.ndarray, *, log10: bool = False, remove_identity: bool = False) -> None:
    import matplotlib.pyplot as plt

    rem_stage = np.nanmedian(rem, axis=0)
    nrem_stage = np.nanmedian(nrem, axis=0)
    if remove_identity:
        identity = np.eye(len(channels))
        rem_stage, nrem_stage = rem_stage - identity, nrem_stage - identity
    difference = rem_stage - nrem_stage
    values = (rem_stage, nrem_stage, difference)
    if log10:
        values = tuple(np.log10(np.maximum(value, 1e-300)) for value in values)
        # Difference must remain REM minus NREM in the original physical scale.
        values = (values[0], values[1], np.log10(np.maximum(rem_stage, 1e-300)) - np.log10(np.maximum(nrem_stage, 1e-300)))
        color_label = "log10 energy"; difference_label = "log10(REM energy) - log10(NREM energy)"
    else:
        color_label = r"$\Phi(H)$"; difference_label = r"REM $\Phi(H)$ - NREM $\Phi(H)$"
    stage_limit = np.nanpercentile(np.abs(np.concatenate((values[0].ravel(), values[1].ravel()))), 99) or 1.0
    diff_limit = np.nanpercentile(np.abs(values[2]), 99) or 1.0
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), constrained_layout=True)
    if log10:
        stage_low = min(np.nanmin(values[0]), np.nanmin(values[1])); stage_high = max(np.nanmax(values[0]), np.nanmax(values[1]))
        display = ((values[0], "magma", stage_low, stage_high, color_label), (values[1], "magma", stage_low, stage_high, color_label), (values[2], "RdBu_r", -diff_limit, diff_limit, difference_label))
    else:
        display = ((values[0], "RdBu_r", -stage_limit, stage_limit, color_label), (values[1], "RdBu_r", -stage_limit, stage_limit, color_label), (values[2], "RdBu_r", -diff_limit, diff_limit, difference_label))
    for axis, (value, cmap, low, high, cbar_label), title in zip(axes, display, ("REM: median across 4 intervals", "NREM: median across 4 intervals", "REM - NREM"), strict=True):
        image = axis.imshow(value, cmap=cmap, vmin=low, vmax=high)
        fig.colorbar(image, ax=axis, label=cbar_label)
        axis.set(title=title, xlabel="Seed channel", ylabel="Receiver channel")
        axis.set_xticks(range(len(channels)), [str(value) for value in channels], rotation=45)
        axis.set_yticks(range(len(channels)), [str(value) for value in channels])
    qualifier = " (identity removed)" if remove_identity else ""
    fig.suptitle(f"{arm.upper()}: {label}{qualifier}; within-stage aggregation = interval median", fontsize=13)
    fig.savefig(output / f"{arm}_{label.lower().replace(' ', '_')}_stage_matrices.png", dpi=200)
    plt.close(fig)


def channel_metric_figure(output: Path, channels: np.ndarray, arm: str, metric: str, rem: np.ndarray, nrem: np.ndarray) -> None:
    import matplotlib.pyplot as plt

    # Total energy and off-diagonal spread span orders of magnitude; plot log10
    # values but calculate the exact permutation test on the same log scale.
    logged = metric in {"total_energy", "spread"}
    transform = lambda value: np.log10(np.maximum(value, 1e-300)) if logged else value
    rem_plot, nrem_plot = transform(rem), transform(nrem)
    difference, p_value = exact_permutation_p(rem_plot, nrem_plot)
    effect = cliffs_delta(rem_plot, nrem_plot)
    adjusted = bh_fdr(p_value)
    title = {"total_energy": "Total response energy", "spread": "Off-diagonal spread", "n_eff": "Effective channel count"}[metric]
    ylabel = f"log10 {title}" if logged else title
    fig, axes = plt.subplots(1, 2, figsize=(18, 5.5), gridspec_kw={"width_ratios": (3.3, 1.35)}, constrained_layout=True)
    x = np.arange(len(channels)); rng = np.random.default_rng(20261129)
    for values, color, name, offset in ((rem_plot, "#c44e52", "REM", -0.14), (nrem_plot, "#4c72b0", "NREM", 0.14)):
        jitter = rng.uniform(-0.04, 0.04, size=values.shape)
        axes[0].scatter(x[None, :] + offset + jitter, values, color=color, alpha=0.75, s=24, label=f"{name} intervals (n=4)")
        axes[0].errorbar(x + offset, np.nanmean(values, axis=0), yerr=np.nanstd(values, axis=0, ddof=1), fmt="_", color=color, capsize=2, linewidth=1.5, label=f"{name} mean ± SD")
    axes[0].set(title=f"{arm.upper()}: {title} by seed channel", xlabel="Seed channel", ylabel=ylabel, xticks=x, xticklabels=[str(value) for value in channels])
    axes[0].legend(ncol=2, fontsize=8)
    axes[0].tick_params(axis="x", rotation=45)

    order = np.argsort(difference)
    axes[1].axvline(0, color="black", linewidth=0.8)
    colors = np.where(p_value[order] < 0.05, "#e17c05", "#555555")
    axes[1].scatter(difference[order], np.arange(len(channels)), c=colors, s=35)
    axes[1].set(title="REM − NREM\n(mean; exploratory)", xlabel=f"Δ {ylabel}", yticks=np.arange(len(channels)), yticklabels=[str(channels[index]) for index in order])
    for y, index in enumerate(order):
        axes[1].text(0.02, y, f"p={p_value[index]:.3f}; q={adjusted[index]:.3f}; δ={effect[index]:+.2f}", transform=axes[1].get_yaxis_transform(), va="center", fontsize=7)
    fig.savefig(output / f"{arm}_{metric}_by_channel_stage_comparison.png", dpi=200)
    plt.close(fig)

    return {"metric": metric, "scale": "log10" if logged else "native", "rem_minus_nrem_mean": difference.tolist(), "exact_permutation_p": p_value.tolist(), "fdr_bh_q_across_16_channels": adjusted.tolist(), "cliffs_delta": effect.tolist()}


def write_matrix_csv(path: Path, matrix: np.ndarray, channels: np.ndarray) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream); writer.writerow(["receiver\\seed", *channels])
        for channel, row in zip(channels, matrix, strict=True):
            writer.writerow([int(channel), *row])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=ROOT / "analysis" / "ecog_green_subset_8_clip01")
    parser.add_argument("--output-root", type=Path, default=ROOT / "analysis" / "ecog_green_stage_comparison_subset_8_clip01")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    input_root, output_root = args.input_root.resolve(), args.output_root.resolve()
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"Output must be new or empty: {output_root}")

    records: dict[str, dict[str, dict[str, object]]] = {arm: {} for arm in ARMS}
    reference_channels: np.ndarray | None = None
    for stage, names in EXPECTED.items():
        for name in names:
            for arm in ARMS:
                arm_root = input_root / name / arm
                required = (arm_root / "summary.json", arm_root / "transition_matrix.csv", arm_root / "energy_matrix.csv", arm_root / "metrics_by_start_seed.csv")
                if not all(path.is_file() for path in required):
                    raise FileNotFoundError(f"Missing completed Green output for {stage}/{name}/{arm}: {arm_root}")
                channels, transition = read_matrix(arm_root / "transition_matrix.csv")
                _, energy = read_matrix(arm_root / "energy_matrix.csv")
                if reference_channels is None: reference_channels = channels
                if not np.array_equal(reference_channels, channels): raise ValueError(f"Channel order differs in {arm_root}")
                records[arm][name] = {"stage": stage, "transition": transition, "energy": energy, "metrics": read_interval_metrics(arm_root / "metrics_by_start_seed.csv", channels)}
    assert reference_channels is not None
    plan = {"independent_unit": "interval", "stages": EXPECTED, "arms": ARMS, "channels": reference_channels.tolist(), "n_per_stage": 4}
    print(json.dumps(plan, indent=2), flush=True)
    if args.dry_run: return 0
    output_root.mkdir(parents=True, exist_ok=True)
    all_results: dict[str, object] = {"design": plan, "statistical_interpretation": {"status": "exploratory", "reason": "Only four independent intervals per stage. Exact permutation resolution is 2/70 = 0.0286 before multiplicity correction; channel and matrix cells are not independent.", "matrix_inference": "No cell-wise matrix hypothesis test is reported. Matrix panels are descriptive.", "channel_inference": "Exact permutation p-values and BH q-values are reported as descriptive diagnostics, not confirmatory claims."}, "arms": {}}
    for arm in ARMS:
        arm_output = output_root / arm; arm_output.mkdir()
        by_stage = {stage: [records[arm][name] for name in names] for stage, names in EXPECTED.items()}
        transitions = {stage: np.stack([record["transition"] for record in rows]) for stage, rows in by_stage.items()}
        energies = {stage: np.stack([record["energy"] for record in rows]) for stage, rows in by_stage.items()}
        matrix_figure(arm_output, reference_channels, arm, "Transition", transitions["REM"], transitions["NREM"])
        matrix_figure(arm_output, reference_channels, arm, "Induced transition", transitions["REM"], transitions["NREM"], remove_identity=True)
        matrix_figure(arm_output, reference_channels, arm, "Energy", energies["REM"], energies["NREM"], log10=True)
        arm_summary: dict[str, object] = {"channel_metrics": {}}
        for label, matrices in (("transition", transitions), ("energy", energies)):
            for stage, values in matrices.items():
                write_matrix_csv(arm_output / f"{label}_{stage.lower()}_median_across_intervals.csv", np.nanmedian(values, axis=0), reference_channels)
                write_matrix_csv(arm_output / f"{label}_{stage.lower()}_mean_across_intervals.csv", np.nanmean(values, axis=0), reference_channels)
            write_matrix_csv(arm_output / f"{label}_rem_minus_nrem_median.csv", np.nanmedian(matrices["REM"], axis=0) - np.nanmedian(matrices["NREM"], axis=0), reference_channels)
        for metric in METRICS:
            values = {stage: np.stack([record["metrics"][metric] for record in rows]) for stage, rows in by_stage.items()}
            arm_summary["channel_metrics"][metric] = channel_metric_figure(arm_output, reference_channels, arm, metric, values["REM"], values["NREM"])
            np.savez_compressed(arm_output / f"{metric}_interval_level_values.npz", channels=reference_channels, rem=values["REM"], nrem=values["NREM"], rem_intervals=np.asarray(EXPECTED["REM"]), nrem_intervals=np.asarray(EXPECTED["NREM"]))
        all_results["arms"][arm] = arm_summary
    (output_root / "summary.json").write_text(json.dumps(all_results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Stage comparison results: {output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
