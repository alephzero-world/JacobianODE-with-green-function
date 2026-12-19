"""Run the FHN GPU comparison or evaluate saved checkpoints on CPU."""

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import subprocess
import sys

from RUN_FHN_GPU_PILOT import (
    DEFAULT_STEPS, EXPERIMENT, GREEN_ARMS, GREEN_JACOBIAN_ARM, GREEN_ROLLOUT_ARM,
    PLATEAU_CONFIG, WIDTHS, run, write,
)


ARMS = ("jacobianode", "spin_stage1", "scaled_jacobianode")


def run_suite(args):
    arms = (args.arm,) if args.arm else ARMS
    if args.plan:
        plan = dict(
            models=arms, seeds=args.seeds, hidden_widths=WIDTHS, noise_percent=args.noise_percent,
            max_updates=args.steps, max_minutes=args.max_minutes or None,
            checkpoint_every_epochs=args.checkpoint_every, checkpoint_minutes=[5, 10, 20],
            fixed_time_budget=args.fixed_time_budget,
            **PLATEAU_CONFIG,
        )
        if "spin_stage1" in arms:
            plan["spin_lr_patience_epochs"] = args.spin_lr_patience
        if args.jacobian_scaling:
            plan["jacobian_scaling"] = args.jacobian_scaling
        plan["plateau_patience"] = args.plateau_patience
        print(json.dumps(plan, indent=2))
        return

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S_%fZ")
    root = (args.output or EXPERIMENT / "outputs" / "main" / stamp).resolve()
    root.mkdir(parents=True, exist_ok=False)
    print(f"Results directory: {root}", flush=True)
    failed = []
    for seed in args.seeds:
        for arm in arms:
            output = root / f"seed-{seed}" / arm
            output.mkdir(parents=True)
            status = dict(seed=seed, arm=arm, status="running")
            write(output / "status.json", status)
            print(f"Starting {arm}, seed {seed}: {output}", flush=True)
            command = [
                sys.executable, "-u", str(Path(__file__).resolve()), "train",
                "--worker", str(output), "--seeds", str(seed), "--arm", arm,
                "--noise-percent", str(args.noise_percent), "--steps", str(args.steps),
                "--max-minutes", str(args.max_minutes), "--checkpoint-every", str(args.checkpoint_every),
                "--spin-lr-patience", str(args.spin_lr_patience),
                "--plateau-patience", str(args.plateau_patience),
            ]
            if args.fixed_time_budget:
                command.append("--fixed-time-budget")
            if args.jacobian_scaling:
                command.extend(("--jacobian-scaling", args.jacobian_scaling))
            result = subprocess.run(command, check=False)
            status.update(status="failed" if result.returncode else "complete", exit_code=result.returncode)
            write(output / "status.json", status)
            if result.returncode:
                failed.append(f"{arm}/seed-{seed}")
                print(f"Run failed: {output}", file=sys.stderr, flush=True)
    if failed:
        raise SystemExit("Failed runs: " + ", ".join(failed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", help="Train each model in its own GPU process.")
    train.add_argument("--seeds", nargs="+", type=int, default=[42])
    train.add_argument("--arm", choices=(*ARMS, *GREEN_ARMS), help="Train this model only.")
    train.add_argument("--jacobian-scaling", choices=("none", "coordinate", "output_only"),
                       help="Override Jacobian coordinates for an explicitly selected Jacobian arm.")
    train.add_argument("--noise-percent", type=int, choices=(0, 1, 5, 10), default=0)
    train.add_argument("--steps", type=int, default=DEFAULT_STEPS, help="Update cap per model.")
    train.add_argument("--max-minutes", type=float, default=90, help="Safety cap per model; 0 disables it.")
    train.add_argument("--checkpoint-every", type=int, default=5, help="Store weights every N epochs.")
    train.add_argument("--spin-lr-patience", type=int, default=5,
                       help="Epoch equivalents before reducing SPIN LR; 0 keeps LR fixed.")
    train.add_argument("--plateau-patience", type=int, default=10,
                       help="Validation checks without improvement before stopping, or a diagnostic threshold with --fixed-time-budget.")
    train.add_argument("--fixed-time-budget", action="store_true",
                       help="Continue through the wall-clock cap after plateau and keep 10/20-minute snapshots comparable.")
    train.add_argument("--output", type=Path, help="New directory for this suite.")
    train.add_argument("--plan", action="store_true", help="Print the configuration.")
    train.add_argument("--worker", type=Path, help=argparse.SUPPRESS)

    check = commands.add_parser("check", help="Check forward predictions and gradients with zero updates.")
    check.add_argument("--cpu", action="store_true")
    check.add_argument("--arm", choices=(*ARMS, *GREEN_ARMS), help="Check this model only.")

    analyze = commands.add_parser("analyze", help="Evaluate saved weights separately on CPU.")
    analyze.add_argument("replay", type=Path, metavar="RUN_DIRECTORY")
    choose = analyze.add_mutually_exclusive_group()
    choose.add_argument("--epoch", type=float, help="Select a saved epoch.")
    choose.add_argument("--minutes", type=float, help="Select the saved epoch nearest this training time.")
    choose.add_argument("--best", action="store_true", help="Select the final validation MSE winner.")
    analyze.add_argument("--at-or-before", action="store_true", help="With --minutes, enforce the time limit.")
    analyze.add_argument("--test", action="store_true", help="Also evaluate the selected weights on test.")
    analyze.add_argument("--export-jacobians", action="store_true",
                         help="Export predicted Jacobian matrices at every saved checkpoint and every clean FHN state.")
    analyze.add_argument("--jacobian-device", choices=("cpu", "gpu"), default="cpu",
                         help="Device for checkpoint Jacobian analysis (default: cpu).")
    analyze.add_argument("--jacobian-batch-size", type=int, default=2048,
                         help="State points per Jacobian evaluation batch.")
    analyze.add_argument("--jacobian-storage-dtype", choices=("float32", "float64"), default="float32",
                         help="Storage dtype for predicted matrices; computation remains float64.")

    args = parser.parse_args()
    if args.command == "train":
        if (args.steps < 1 or args.checkpoint_every < 1 or args.spin_lr_patience < 0 or args.plateau_patience < 1
                or not math.isfinite(args.max_minutes) or args.max_minutes < 0):
            train.error("steps and checkpoint interval must be positive; scheduler patience and time cap must be nonnegative")
        if args.fixed_time_budget and args.max_minutes <= 0:
            train.error("--fixed-time-budget requires a positive --max-minutes cap")
        if len(set(args.seeds)) != len(args.seeds) or any(not 0 <= seed < 2**32 for seed in args.seeds):
            train.error("seeds must be distinct uint32 integers")
        if args.jacobian_scaling and args.arm not in ("jacobianode", "scaled_jacobianode", *GREEN_ARMS):
            train.error("--jacobian-scaling requires a selected Jacobian arm")
        if args.arm in GREEN_ARMS:
            scaling = "output_only" if args.arm == GREEN_ROLLOUT_ARM else "none"
            if args.jacobian_scaling not in (None, scaling):
                train.error(f"{args.arm} requires {scaling} Jacobian scaling")
            args.jacobian_scaling = scaling
        if not args.worker:
            return run_suite(args)
        args.seed, = args.seeds
        args.cpu = args.check = False
        args.main_run = args.worker
        args.coordinate_scaled = args.arm == "scaled_jacobianode"
        if args.jacobian_scaling is None:
            args.jacobian_scaling = "coordinate" if args.coordinate_scaled else "none"
        return run(args)

    if args.command == "check":
        args.check, args.seed, args.noise_percent = True, 42, 0
        for args.arm in (args.arm,) if args.arm else ARMS:
            args.coordinate_scaled = args.arm == "scaled_jacobianode"
            if args.arm == GREEN_ROLLOUT_ARM:
                args.jacobian_scaling = "output_only"
            elif args.arm == GREEN_JACOBIAN_ARM:
                args.jacobian_scaling = "none"
            print(f"Checking {args.arm}", flush=True)
            run(args)
        return

    if any(value is not None and (not math.isfinite(value) or value < 0) for value in (args.epoch, args.minutes)):
        analyze.error("epoch or minutes must be finite and nonnegative")
    if args.test and args.epoch is None and args.minutes is None and not args.best:
        analyze.error("--test requires --epoch, --minutes, or --best")
    if args.at_or_before and args.minutes is None:
        analyze.error("--at-or-before requires --minutes")
    if args.export_jacobians and (args.epoch is not None or args.minutes is not None or args.best):
        analyze.error("--export-jacobians processes every saved checkpoint; do not combine it with --epoch, --minutes, or --best")
    if args.jacobian_batch_size < 1:
        analyze.error("--jacobian-batch-size must be positive")
    args.replay = args.replay.resolve()
    config = json.loads((args.replay / "config.json").read_text(encoding="utf-8"))
    args.arm = config["arm"]
    args.seed = config["seed"]
    args.noise_percent = config["noise_percent"]
    args.data_sha256 = config["data_sha256"]
    args.jacobian_scaling = config.get(
        "jacobian_scaling", "coordinate" if config.get("coordinate_scaled", False) else "none"
    )
    args.cpu, args.check = args.jacobian_device == "cpu", False
    args.include_best = args.arm in GREEN_ARMS
    return run(args)


if __name__ == "__main__":
    main()
