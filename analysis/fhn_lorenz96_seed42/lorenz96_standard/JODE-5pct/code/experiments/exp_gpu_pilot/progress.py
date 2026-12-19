"""Store model weights on the validation timeline and evaluate them on demand."""

import csv
import json
import time

import numpy as np

from experiments.exp13_converged_quadrature.common import write


TIME_MARKS = (300, 600, 1200)


def save_weights(path, weights):
    temporary = path.with_suffix(".partial")
    with temporary.open("wb") as stream:
        np.savez(stream, **weights)
    temporary.replace(path)


class Checkpoints:
    def __init__(self, output, every, steps_per_epoch, *, validation_targets=None):
        self.directory = output / "checkpoints"
        self.directory.mkdir()
        self.period = every * steps_per_epoch
        self.steps_per_epoch = steps_per_epoch
        self.index = {}
        self.previous = None
        self.milestones = iter(TIME_MARKS)
        self.next_mark = next(self.milestones, None)
        self.validation_targets = dict(validation_targets or {})

    def save(self, snapshot, tag):
        row, weights = snapshot
        step = str(row["step"])
        if step not in self.index:
            filename = f"step_{row['step']:06d}.npz"
            save_weights(self.directory / filename, weights)
            self.index[step] = {**row, "file": filename, "tags": []}
        if tag not in self.index[step]["tags"]:
            self.index[step]["tags"].append(tag)

    def record(self, step, elapsed, mse, lr, weights, *, final=False):
        snapshot = ({"step": step, "epoch": step / self.steps_per_epoch,
                     "elapsed_seconds": elapsed, "val_clean_mse": mse,
                     "learning_rate": lr}, weights)
        if step == 0 or step % self.period == 0:
            self.save(snapshot, "initial" if step == 0 else "periodic")
        if mse is not None:
            for name, target in list(self.validation_targets.items()):
                if mse <= target:
                    self.save(snapshot, f"first_at_or_below_{name}")
                    del self.validation_targets[name]
        while self.next_mark is not None and elapsed >= self.next_mark:
            mark = self.next_mark // 60
            self.save(self.previous, f"{mark}min_before")
            self.save(snapshot, f"{mark}min_after")
            self.next_mark = next(self.milestones, None)
        if final:
            self.save(snapshot, "final")
        self.previous = snapshot
        write(self.directory / "index.json", list(self.index.values()))


def reached_time_limit(args, started):
    return bool(args.max_minutes and time.perf_counter() - started >= args.max_minutes * 60)


def export_jacobian_matrices(args, data, manifest, rows, restore, predict_jacobian, jacobian):
    """Export one physical model Jacobian per requested state and checkpoint."""

    root = args.replay / "analysis" / "jacobian_matrices"
    root.mkdir(parents=True, exist_ok=True)
    dtype = np.dtype(args.jacobian_storage_dtype)
    splits = getattr(args, "jacobian_splits", ("train", "val", "test"))

    state_parts, split_parts, trajectory_parts, time_index_parts = [], [], [], []
    for split in splits:
        trajectories = data[split]["clean"]
        trajectory_ids = data[split]["ids"]
        count, time_count, dim = trajectories.shape
        state_parts.append(trajectories.reshape(-1, dim))
        split_parts.append(np.full(count * time_count, split, dtype="U5"))
        trajectory_parts.append(np.repeat(trajectory_ids, time_count))
        time_index_parts.append(np.tile(np.arange(time_count, dtype=np.int32), count))

    states = np.concatenate(state_parts).astype(np.float64, copy=False)
    split_names = np.concatenate(split_parts)
    trajectory_ids = np.concatenate(trajectory_parts).astype(np.int16, copy=False)
    time_indices = np.concatenate(time_index_parts)
    state_path = root / "state_points.npz"
    temporary = state_path.with_suffix(".partial")
    with temporary.open("wb") as stream:
        np.savez_compressed(
            stream,
            **{("states_xy" if dim == 2 else "states"): states},
            split=split_names,
            trajectory_id=trajectory_ids,
            time_index=time_indices,
            time=time_indices.astype(np.float64) * manifest["dt"],
            jacobian_true=jacobian(states),
        )
    temporary.replace(state_path)

    index_path = root / "index.json"
    index = {
        "description": "Predicted model Jacobians at every saved checkpoint for every clean state in the selected splits.",
        "run": json.loads((args.replay / "config.json").read_text(encoding="utf-8")),
        "state_file": "state_points.npz",
        "state_count": int(len(states)),
        "split_counts": {split: int(len(data[split]["clean"]) * data[split]["clean"].shape[1])
                         for split in splits},
        "matrix_convention": f"d(vector field output) / d(state input); shape (n_states, {dim}, {dim})",
        "state_names": manifest.get("state_names", ["x", "y"]),
        "computation_dtype": "float64",
        "storage_dtype": str(dtype),
        "checkpoints": [],
    }
    write(index_path, index)
    batch_size = args.jacobian_batch_size
    for row in sorted(rows, key=lambda item: item["step"]):
        checkpoint_path = (args.replay / row["file"] if row["file"] == "best_params.npz"
                           else args.replay / "checkpoints" / row["file"])
        with np.load(checkpoint_path, allow_pickle=False) as weights:
            model = restore(weights)

        filename = f"step_{int(row['step']):06d}.npz"
        output_path = root / filename
        temporary = output_path.with_suffix(".partial")
        mapped = np.lib.format.open_memmap(
            temporary.with_suffix(".npy"), mode="w+", dtype=dtype, shape=(len(states), dim, dim)
        )
        for start in range(0, len(states), batch_size):
            stop = min(start + batch_size, len(states))
            values = np.asarray(predict_jacobian(model, states[start:stop]), dtype=dtype)
            if not np.isfinite(values).all():
                raise FloatingPointError(f"Nonfinite Jacobian at checkpoint {row['step']}, states {start}:{stop}")
            mapped[start:stop] = values
        mapped.flush()
        del mapped
        # Store each checkpoint matrix as a compressed archive, then atomically publish it.
        matrix_path = temporary.with_suffix(".npy")
        predicted = np.load(matrix_path, mmap_mode="r")
        with temporary.open("wb") as archive_stream:
            np.savez_compressed(archive_stream, jacobian_pred=predicted)
        del predicted
        matrix_path.unlink()
        temporary.replace(output_path)

        index["checkpoints"].append({
            **row,
            "file": filename,
            "bytes": int(output_path.stat().st_size),
        })
        write(index_path, index)
        print(f"Exported Jacobians: step {row['step']} | {len(states)} states | {output_path}", flush=True)
    return index_path


def best_checkpoint(root):
    metrics = json.loads((root / "metrics.json").read_text(encoding="utf-8"))
    with (root / "history.csv").open(newline="", encoding="utf-8") as stream:
        row = next(row for row in csv.DictReader(stream) if int(row["step"]) == metrics["best_step"])
    return {"file": "best_params.npz", "tags": ["best"], "step": int(row["step"]),
            "epoch": float(row["epoch"]), "elapsed_seconds": float(row["elapsed_seconds"]),
            "val_clean_mse": float(row["val_clean_mse"]), "learning_rate": float(row["learning_rate"])}


def analyze_run(args, data, manifest, restore, predict_jacobian, test_metrics, jacobian):
    root = args.replay
    directory = root / "checkpoints"
    rows = json.loads((directory / "index.json").read_text(encoding="utf-8"))
    if getattr(args, "export_jacobians", False) and not rows:
        raise SystemExit(f"No saved checkpoints found in {directory / 'index.json'}.")
    if args.epoch is not None:
        rows = [row for row in rows if row["epoch"] == args.epoch]
        if not rows:
            raise SystemExit(f"Epoch {args.epoch:g} was not saved. See {directory / 'index.json'}.")
    elif args.minutes is not None:
        target = args.minutes * 60
        if args.at_or_before:
            rows = [row for row in rows if row["elapsed_seconds"] <= target]
        rows = [min(rows, key=lambda row: (abs(row["elapsed_seconds"] - target), row["elapsed_seconds"]))]
    elif args.best:
        rows = [best_checkpoint(root)]

    if getattr(args, "export_jacobians", False):
        if getattr(args, "include_best", False):
            best = best_checkpoint(root)
            matching = next((row for row in rows if row["step"] == best["step"]), None)
            if matching is None:
                rows.append(best)
            else:
                matching["tags"].extend(best["tags"])
        path = export_jacobian_matrices(
            args, data, manifest, rows, restore, predict_jacobian, jacobian
        )
        print(path, flush=True)
        return path

    values = data["val"]["clean"]
    states = values.reshape(-1, values.shape[-1])
    truth = jacobian(states)
    denominator = np.linalg.norm(truth)
    summary = []
    for row in sorted(rows, key=lambda row: row["step"]):
        path = (root if args.best else directory) / row["file"]
        with np.load(path, allow_pickle=False) as weights:
            model = restore(weights)
        predicted = np.asarray(predict_jacobian(model, states))
        error = float(np.linalg.norm(predicted - truth) / denominator)
        summary.append({**row, "jacobian_relative_frobenius_error": error if np.isfinite(error) else None})

    analysis = root / "analysis"
    analysis.mkdir(exist_ok=True)
    if args.epoch is not None or args.minutes is not None or args.best:
        (result,) = summary
        if args.test:
            result["test"] = test_metrics(model)
        name = "best" if args.best else f"step_{result['step']:06d}"
        write(analysis / f"{name}.json", result)
        save_weights(analysis / f"{name}_jacobians.npz", {
            "states": states, "jacobian_true": truth, "jacobian_pred": predicted,
        })
        print(json.dumps(result, indent=2))
        return

    path = analysis / "jacobian_history.csv"
    temporary = path.with_suffix(".partial")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    temporary.replace(path)
    print(path, flush=True)
