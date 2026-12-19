"""Run one 5% observation-noise JODE fit on the archived Lorenz-96 data."""
import argparse
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if args.cpu and not args.check:
        parser.error("--cpu is available only with --check")
    if not args.check and args.output.exists():
        parser.error("Output already exists. Choose a new directory.")
    from RUN_FHN_GPU_PILOT import WIDTHS, run
    assert WIDTHS == (512, 512)
    run(SimpleNamespace(
        arm="jacobianode", seed=42, cpu=args.cpu, check=args.check,
        steps=250_000, max_minutes=60., plateau_patience=50,
        fixed_time_budget=True, main_run=args.output.resolve(),
        checkpoint_every=100, paper_training=True, benchmark="lorenz96",
        dataset=(HERE.parent / "data").resolve(), noise_percent=5,
        jacobian_scaling="none",
    ))

if __name__ == "__main__":
    main()
