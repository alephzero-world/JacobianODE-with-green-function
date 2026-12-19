"""CPU-only reproducibility check for the MAS560 draft. No fitting or downloads."""
import argparse
import csv
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

P = Path(__file__).resolve().parents[1]
I = P / "inputs"
S = P / "scripts"
MODELS = ("JODE", "sJODE", "gJODE", "SPIN", "TS-JODE")


def rows(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def compare(path):
    expected, actual = rows(I / path.name), rows(path)
    if not expected or len(expected) != len(actual):
        raise ValueError(f"{path.name}: row count")
    for i, (a, b) in enumerate(zip(expected, actual, strict=True), 2):
        if a.keys() != b.keys():
            raise ValueError(f"{path.name}: schema changed")
        for key, val in a.items():
            if val == b[key]:
                continue
            try:
                matches = math.isclose(float(val), float(b[key]), rel_tol=2e-7, abs_tol=1e-8)
            except ValueError:
                matches = False
            if not matches:
                raise ValueError(f"{path.name}, row {i}, {key}: {val!r} versus {b[key]!r}")
    print(f"Matched {len(expected)} records in {path.name}", flush=True)


def verify_native(path):
    data = rows(path / "green_relative_error_all_steps.csv")
    combined = {(r["model"], int(r["horizon_steps"])): r for r in rows(I / "green_all_horizons.csv")
                if r["aggregation"] == "mean per-origin relative Frobenius"}
    mae = {(r["model"], int(r["step"])): float(r["mean_green_absolute_entry_error"])
           for r in rows(I / "green_endpoint_diagnostics.csv")}
    if len(combined) != 1000 or len(mae) != 35 or [int(r["step"]) for r in data] != list(range(1, 201)):
        raise ValueError("L96-M table coverage")
    for r in data:
        for model in MODELS:
            k = model, int(r["step"])
            label = "SPIN Stage 1" if model == "SPIN" else model
            percent = float(r[label + "_relative_frobenius_error"]) * 100
            if not math.isclose(percent, float(combined[k]["green_relative_frobenius_error_percent"]), rel_tol=1e-9):
                raise ValueError(f"Percent conversion failed at {k}")
            if k in mae and not math.isclose(float(r[label + "_absolute_entry_error"]), mae[k], rel_tol=1e-9):
                raise ValueError(f"Entry MAE failed at {k}")
    print("Matched 1,000 L96-M percentages and 35 entry MAEs.", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="Path to analysis/fhn_lorenz96_seed42 at the pinned commit")
    p.add_argument("--out", type=Path, help="An empty directory to retain results (temporary by default)")
    args = p.parse_args()
    root = args.root.resolve()
    if not (root / "verify.py").is_file():
        p.error("Point root to the directory containing verify.py.")
    if not __debug__:
        p.error("Run with Python assertions enabled.")
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) if args.out is None else args.out.resolve()
        out.mkdir(exist_ok=True, parents=True)
        if any(out.iterdir()):
            p.error("Choose an empty output directory.")
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1",
                   VECLIB_MAXIMUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
        def run(script, *params):
            print("Running", script.name, flush=True)
            subprocess.run([sys.executable, str(script), *map(str, params)], check=True, env=env)
        run(S / "audit.py", root, out)
        run(root / "verify.py", "--green")
        multi = "lorenz96_multiscale"
        run(root / multi / "analyze_green_all_steps.py", root / multi, out / multi)
        verify_native(out / multi)
        for name in ("fhn_modes", "lorenz_modes", "fhn_path_check"):
            run(S / (name + ".py"), root, out)
        for name in ("rows", "checkpoints", "rank_counts", "endpoint", "directions", "refinement",
                     "regimes", "lorenz_modes", "swaps", "dense_paths", "lorenz_origin_groups"):
            compare(out / (name + ".csv"))
        print("Archive and all manuscript-specific checks passed.")


if __name__ == "__main__":
    main()
