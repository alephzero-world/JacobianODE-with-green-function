"""Store GPU training weights on the validation timeline."""

import json
import time

import numpy as np



TIME_MARKS = (300, 600, 1200)


def write(path, value):
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def save_weights(path, weights):
    temporary = path.with_suffix(".partial")
    with temporary.open("wb") as stream:
        np.savez(stream, **weights)
    temporary.replace(path)


class Checkpoints:
    def __init__(self, output, every, steps_per_epoch):
        self.directory = output / "checkpoints"
        self.directory.mkdir()
        self.period = every * steps_per_epoch
        self.steps_per_epoch = steps_per_epoch
        self.index = {}
        self.previous = None
        self.milestones = iter(TIME_MARKS)
        self.next_mark = next(self.milestones, None)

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
