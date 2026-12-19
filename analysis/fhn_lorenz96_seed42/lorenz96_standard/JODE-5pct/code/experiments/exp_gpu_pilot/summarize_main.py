"""Produce shareable tables from the downloaded FHN GPU experiment."""

import csv
import gzip
import json
from pathlib import Path
import shutil

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "analysis/fhn_gpu_main_2026-11-21"
DEST = ROOT / "code/experiments/exp_gpu_pilot/reports/2026-11-21_main"
DATA = ROOT / "code/experiments/exp05_fhn/datasets/paper_sampling/fhn_noise_00.npz"
ARMS = ("jacobianode", "spin_stage1", "scaled_jacobianode")
METRICS = ("window_free_mse", "rollout_free_mse", "jacobian_relative_frobenius_error",
           "train_seconds", "optimizer_updates", "best_step", "best_validation_clean_mse")


def write_csv(path, fields, rows):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    with np.load(DATA, allow_pickle=False) as data:
        test_ids = data["test_ids"].copy()
        times = data["times"].copy()
        clean = data["clean_values"][test_ids].copy()
    all_rows = []
    for seed in range(42, 47):
        for arm in ARMS:
            source = SOURCE / "results" / f"seed-{seed}" / arm
            target = DEST / "runs" / f"seed-{seed}" / arm
            target.mkdir(parents=True, exist_ok=True)
            status = json.loads((source / "status.json").read_text(encoding="utf-8"))
            assert status["status"] == "complete" and status["exit_code"] == 0
            metric = json.loads((source / "metrics.json").read_text(encoding="utf-8"))
            config = json.loads((source / "config.json").read_text(encoding="utf-8"))
            assert config["data_sha256"] == "4051f680e5fd82f5552f8c1c20ebad3773992f768717e157326bf328dbaca7e2"
            assert config["seed"] == seed and config["arm"] == arm
            for name in ("metrics.json", "config.json", "status.json", "history.csv",
                         "predictions.npz", "best_params.npz"):
                shutil.copy2(source / name, target / name)
            shutil.copy2(source / "checkpoints/index.json", target / "checkpoint_index.json")
            shutil.copy2(source / "analysis/jacobian_history.csv", target / "jacobian_history.csv")
            saved = json.loads((source / "checkpoints/index.json").read_text(encoding="utf-8"))
            chosen = [row for row in saved if any(
                tag in ("5min_before", "10min_before", "20min_before") for tag in row["tags"]
            )]
            checkpoint_dir = target / "checkpoints"
            checkpoint_dir.mkdir(exist_ok=True)
            for row in chosen:
                with np.load(source / "checkpoints" / row["file"], allow_pickle=False) as weights:
                    np.savez_compressed(checkpoint_dir / row["file"], **dict(weights))
            (checkpoint_dir / "index.json").write_text(
                json.dumps(chosen, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            with np.load(source / "predictions.npz", allow_pickle=False) as arrays:
                w_true = arrays["windows_true"]
                w_pred = arrays["windows_pred"]
                roll_true = arrays["rollout_true"]
                roll_pred = arrays["rollout_pred"]
                states = arrays["jacobian_states"]
                jt = arrays["jacobian_true"]
                jp = arrays["jacobian_pred"]
                assert w_true.shape == (384, 25, 2) and states.shape == (9608, 2)
                assert np.allclose(states, clean.reshape(-1, 2))
                assert np.allclose(roll_true, clean[:, :115])
                assert np.allclose(w_true, np.stack([v[s:s+25] for v in clean for s in range(0, 1201-24, 25)]))
                assert np.isclose(np.mean((w_pred[:, 15:] - w_true[:, 15:])**2), metric["window_free_mse"])
                assert np.isclose(np.mean((roll_pred[:, 15:] - roll_true[:, 15:])**2), metric["rollout_free_mse"])
                assert np.isclose(np.linalg.norm(jp-jt)/np.linalg.norm(jt), metric["jacobian_relative_frobenius_error"])
                fields = ["test_index", "trajectory_id", "time_index", "time", "x", "y",
                          "true_J00", "true_J01", "true_J10", "true_J11",
                          "pred_J00", "pred_J01", "pred_J10", "pred_J11"]
                rows = ((i, int(test_ids[i]), t, float(times[t]), *states[i*1201+t],
                         *jt[i*1201+t].reshape(-1), *jp[i*1201+t].reshape(-1))
                        for i in range(8) for t in range(1201))
                write_csv(target / "jacobian_at_truth_states.csv.gz", fields, rows)
                fields = ["test_index", "trajectory_id", "window_index", "window_start_index",
                          "lead_step", "time_index", "time", "true_x", "true_y", "pred_x", "pred_y"]
                rows = ((i, int(test_ids[i]), j, j*25, k, j*25+14+k, float(times[j*25+14+k]),
                         *w_true[i*48+j, 14+k], *w_pred[i*48+j, 14+k])
                        for i in range(8) for j in range(48) for k in range(1, 11))
                write_csv(target / "forecast_10step.csv.gz", fields, rows)
                fields = ["test_index", "trajectory_id", "lead_step", "time_index", "time",
                          "true_x", "true_y", "pred_x", "pred_y"]
                rows = ((i, int(test_ids[i]), k, 14+k, float(times[14+k]),
                         *roll_true[i, 14+k], *roll_pred[i, 14+k])
                        for i in range(8) for k in range(1, 101))
                write_csv(target / "forecast_100step.csv.gz", fields, rows)
                field_true = arrays["vector_field_true"]
                field_pred = arrays["vector_field_pred"]
                fields = ["test_index", "trajectory_id", "window_index", "time_index", "time",
                          "x", "y", "true_dxdt", "true_dydt", "pred_dxdt", "pred_dydt"]
                rows = ((i, int(test_ids[i]), j, j*25+14, float(times[j*25+14]),
                         *w_true[i*48+j, 14], *field_true[i*48+j], *field_pred[i*48+j])
                        for i in range(8) for j in range(48))
                write_csv(target / "vector_field_at_window_anchors.csv.gz", fields, rows)
            all_rows.append([seed, arm, *(metric[k] for k in METRICS), metric["stop_reason"]])
    write_csv(DEST / "metrics_all.csv", ["seed", "model", *METRICS, "stop_reason"], all_rows)
    summary = []
    for arm in ARMS:
        rows = [row for row in all_rows if row[1] == arm]
        for index, name in enumerate(METRICS, 2):
            values = np.array([r[index] for r in rows], dtype=float)
            summary.append((arm, name, float(values.mean()), float(values.std(ddof=1)),
                            float(values.min()), float(values.max()), len(values)))
    write_csv(DEST / "metrics_summary.csv", ["model", "metric", "mean", "sample_std", "min", "max", "n"], summary)
    print(f"Validated and exported {len(all_rows)} runs to {DEST}")


if __name__ == "__main__":
    main()
