"""Check the archived seed-42 metrics against datasets and saved predictions."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
BENCHMARKS = {
    "fhn_noise00": ("FHN 0%", "fhn_noise_00.npz"),
    "fhn_noise05": ("FHN 5%", "fhn_noise_05.npz"),
    "lorenz96_standard": ("Lorenz-96 기본", "lorenz96.npz"),
    "lorenz96_multiscale": ("Lorenz-96 다중 시간척도", "lorenz96_multiscale_20x.npz"),
}
MODEL_NAMES = {
    "JODE": "JODE",
    "sJODE": "sJODE",
    "gJODE": "gJODE",
    "TS-JODE": "TS-JODE",
    "SPIN-Stage1": "SPIN",
}
STARTS = (100, 500, 900)
STEPS = 200
SUBSTEPS = 32


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_bytes())


def reference_jacobian(states, manifest):
    dim = states.shape[-1]
    jacobian = np.zeros((*states.shape, dim), dtype=np.float64)
    if dim == 2:
        jacobian[..., 0, 0] = (1 - states[..., 0] ** 2) / manifest["epsilon"]
        jacobian[..., 0, 1] = -1 / manifest["epsilon"]
        jacobian[..., 1, 0] = 1
        return jacobian

    i = np.arange(dim)
    jacobian[..., i, i] = -1
    jacobian[..., i, (i + 1) % dim] = states[..., (i - 1) % dim]
    jacobian[..., i, (i - 2) % dim] = -states[..., (i - 1) % dim]
    jacobian[..., i, (i - 1) % dim] = states[..., (i + 1) % dim] - states[..., (i - 2) % dim]
    if "rate" in manifest:
        jacobian *= np.asarray(manifest["rate"])[:, None]
    return jacobian


def propagate_midpoint(jacobians, dt):
    from scipy.linalg import expm

    count, _, dim, _ = jacobians.shape
    phi = np.broadcast_to(np.eye(dim), (count, dim, dim)).copy()
    output = np.empty((STEPS, count, dim, dim))
    for step in range(STEPS):
        for substep in range(SUBSTEPS):
            weight = (substep + 0.5) / SUBSTEPS
            matrix = (1 - weight) * jacobians[:, step] + weight * jacobians[:, step + 1]
            phi = expm(matrix * (dt / SUBSTEPS)) @ phi
        output[step] = phi
    return output


def midpoint_paths(jacobians, shape):
    full = jacobians.reshape(*shape, shape[-1])
    return np.stack([trajectory[start:start + STEPS + 1] for trajectory in full for start in STARTS])


def verify_benchmark(name, basic, green):
    title, data_file = BENCHMARKS[name]
    folder = ROOT / name
    dataset = folder / "data" / data_file
    with dataset.open("rb") as stream:
        data_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    manifest = read_json(folder / "data/manifest.json")
    warmup = manifest.get("warmup", manifest.get("warmup_steps"))
    stride = manifest["window_stride"]
    window_length = warmup + manifest["forecast_steps"]
    rollout_length = warmup + manifest.get("rollout_steps", 100)
    jac_stride = manifest.get("jacobian_eval_stride", 1)
    with np.load(dataset, allow_pickle=False) as archive:
        ids = [archive[f"{split}_ids"] for split in ("train", "val", "test")]
        clean = archive["clean_values"] if "clean_values" in archive else archive["values"]
        test = clean[ids[-1]]
        t = archive["times"]
        np.testing.assert_allclose(np.diff(t), manifest["dt"], rtol=1e-10, atol=0)
    np.testing.assert_array_equal([len(split) for split in ids], [26, 6, 8])
    np.testing.assert_array_equal(np.sort(np.concatenate(ids)), np.arange(len(clean)))

    test_windows = np.stack([x[i:i + window_length] for x in test
                             for i in range(0, x.shape[0] - window_length + 1, stride)])
    test_states = test[:, ::jac_stride].reshape(-1, test.shape[-1])
    analytic_jacobian = reference_jacobian(test_states, manifest)
    is_multiscale = name == "lorenz96_multiscale"
    true_green = None

    for model_folder, model in MODEL_NAMES.items():
        run = folder / model_folder
        config = read_json(run / "config.json")
        metrics = read_json(run / "metrics.json")
        if config["seed"] != 42 or config["data_sha256"] != data_hash:
            raise ValueError(f"{name}/{model}: run seed or dataset hash does not match")
        with np.load(run / "predictions.npz", allow_pickle=False) as predictions:
            np.testing.assert_array_equal(predictions["jacobian_states"], test_states)
            np.testing.assert_allclose(predictions["jacobian_true"], analytic_jacobian, rtol=1e-14, atol=0)
            np.testing.assert_array_equal(predictions["windows_true"], test_windows)
            np.testing.assert_array_equal(predictions["rollout_true"], test[:, :rollout_length])
            predicted_jacobian = predictions["jacobian_pred"]
            true_jacobian = predictions["jacobian_true"]
            window_mse = np.mean((predictions["windows_pred"][:, warmup:] - test_windows[:, warmup:]) ** 2)
            rollout_mse = np.mean(
                (predictions["rollout_pred"][:, warmup:] - test[:, warmup:rollout_length]) ** 2
            )
            jacobian_error = np.linalg.norm(predicted_jacobian - true_jacobian) / np.linalg.norm(true_jacobian)
            if is_multiscale:
                # Origin IDs index the saved test split, not the full dataset.
                green_ids = predictions["green_origin_trajectory_ids"]
                green_starts = predictions["green_origin_start_indices"]
                last_start = len(t) - STEPS - 1
                np.testing.assert_array_equal(green_ids, np.repeat(np.arange(len(test)), 3))
                np.testing.assert_array_equal(green_starts, np.tile((0, last_start // 2, last_start), len(test)))
                expected = np.stack([test[tid, start:start + STEPS + 1]
                                     for tid, start in zip(green_ids, green_starts, strict=True)])
                np.testing.assert_allclose(
                    predictions["green_path_jacobian_true"], reference_jacobian(expected, manifest),
                    rtol=1e-14, atol=0,
                )

        np.testing.assert_allclose(
            (window_mse, rollout_mse, jacobian_error),
            (metrics["window_free_mse"], metrics["rollout_free_mse"],
             metrics["jacobian_relative_frobenius_error"]), rtol=1e-12, atol=0,
        )
        combined = basic[title, model]
        np.testing.assert_allclose(
            (window_mse, rollout_mse, 100 * jacobian_error),
            [float(combined[key]) for key in ("window_mse", "rollout_mse", "jacobian_relative_error_percent")],
            rtol=1e-12, atol=0,
        )
        if green is not None:
            if is_multiscale:
                from lorenz96_multiscale.analyze_green_all_steps import calculate

                errors = 100 * calculate(run)["relative_error"]
            else:
                if true_green is None:
                    true_green = propagate_midpoint(midpoint_paths(true_jacobian, test.shape), manifest["dt"])
                pred_green = propagate_midpoint(midpoint_paths(predicted_jacobian, test.shape), manifest["dt"])
                denom = np.linalg.norm(true_green.reshape(STEPS, -1), axis=1)
                errors = 100 * np.linalg.norm((pred_green - true_green).reshape(STEPS, -1), axis=1) / denom
            np.testing.assert_allclose(
                errors, [green[title, model, step] for step in range(1, STEPS + 1)], rtol=1e-12, atol=1e-12,
            )
        print(f"{name}/{model_folder}: checked metrics" + (" and Green horizons 1-200" if green else ""), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmarks", nargs="*", metavar="BENCHMARK", help=", ".join(BENCHMARKS))
    parser.add_argument("--green", action="store_true", help="also recompute all 200 saved Green horizons")
    args = parser.parse_args()
    selected = args.benchmarks or BENCHMARKS
    if any(name not in BENCHMARKS for name in selected):
        parser.error("choose a benchmark listed in --help")
    basic = {(row["benchmark"], row["model"]): row for row in csv_rows(ROOT / "basic_metrics.csv")}
    green = None
    if args.green:
        green = {(row["benchmark"], row["model"], int(row["horizon_steps"])):
                 float(row["green_relative_frobenius_error_percent"])
                 for row in csv_rows(ROOT / "green_all_horizons.csv")}
    for name in selected:
        verify_benchmark(name, basic, green)


if __name__ == "__main__":
    main()
