"""Plot the FHN 0% and multiscale Lorenz-96 Green response CSV files."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
MODELS = ("JODE", "sJODE", "gJODE", "SPIN Stage 1", "TS-JODE")
COLORS = {"JODE": "#2166ac", "sJODE": "#e08214", "gJODE": "#1b9e77",
          "SPIN Stage 1": "#b2182b", "TS-JODE": "#762a83"}


def plot(title, values, output, markers):
    fig, ax = plt.subplots(figsize=(10.2, 6), constrained_layout=True)
    for model in MODELS:
        if model not in values:
            continue
        points = np.asarray(sorted(values[model]))
        ax.plot(points[:, 0], points[:, 1], label=model, color=COLORS[model],
                linewidth=1.8, marker="o" if markers else None, markersize=5)
    ax.axhline(100, color="#555555", linestyle="--", linewidth=1, label="relative error = 100%")
    ax.set_yscale("log")
    ax.set_xlim(1, 200)
    ax.set_xticks((1, 10, 50, 100, 150, 200))
    ax.set_xlabel("Horizon (steps)")
    ax.set_ylabel("Green relative error (%)")
    ax.set_title(title)
    ax.grid(True, which="both", alpha=.25)
    ax.legend(ncol=2)
    for suffix in ("png", "svg"):
        fig.savefig(output.with_suffix("." + suffix), dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    fhn = {}
    with (ROOT / "green/green_relative_error_all_horizons.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["benchmark"] == "FHN · clean":
                fhn.setdefault(row["model"], []).append(
                    (int(row["horizon_steps"]), float(row["relative_error_percent"])))
    plot("FHN 0%", fhn, ROOT / "fhn00_ts_jode/green_fhn00", False)
    multi = {}
    with (ROOT / "lorenz96_multiscale/green_metrics.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            model = "SPIN Stage 1" if row["model"] == "SPIN" else row["model"]
            multi.setdefault(model, []).append(
                (int(row["step"]), 100 * float(row["mean_green_relative_frobenius_error"])))
    plot("Lorenz-96 multi-time", multi, ROOT / "lorenz96_multiscale/green_multitime", True)


if __name__ == "__main__":
    main()
