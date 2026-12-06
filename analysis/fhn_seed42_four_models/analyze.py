"""Recompute the archived FHN results from the data, predictions and histories."""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from RUN_FHN_GPU_PILOT import MODELS, load_data, reference_functions, windows


ROOT = Path(__file__).resolve().parent
HORIZONS = (1, 5, 10, 20, 50, 100, 200)
STARTS = (100, 500, 900)
SUBSTEPS = 32


def propagate(matrices, dt):
    # Use the same midpoint matrix exponential and trapezoidal energy
    # calculation as the original analysis, along the stored Jacobian paths.
    count, length, dim, _ = matrices.shape
    phi = np.broadcast_to(np.eye(dim), (count, dim, dim)).copy()
    integral = np.zeros_like(phi)
    responses, energies = {}, {}
    for step in range(length - 1):
        for substep in range(SUBSTEPS):
            alpha = (substep + .5) / SUBSTEPS
            matrix = matrices[:, step] * (1 - alpha) + matrices[:, step + 1] * alpha
            next_phi = expm(matrix * (dt / SUBSTEPS)) @ phi
            integral += (phi ** 2 + next_phi ** 2) * (dt / (2 * SUBSTEPS))
            phi = next_phi
        if step + 1 in HORIZONS:
            responses[step + 1] = phi.copy()
            energies[step + 1] = integral.sum(axis=(1, 2)).mean()
    return responses, energies


def select_paths(matrices):
    return np.stack([trajectory[s:s + HORIZONS[-1] + 1]
                     for trajectory in matrices for s in STARTS])


def read_run(run, model, noise, data, manifest, data_sha256, reference_jacobian):
    config = json.loads((run / "config.json").read_bytes())
    scores = json.loads((run / "metrics.json").read_bytes())
    assert (config["seed"], config["noise_percent"], config["data_sha256"]) == (42, noise, data_sha256)
    assert (config["arm"], config.get("jacobian_scaling")) == MODELS[model]
    if model == "gJODE":
        assert config["trajectory_solver"] == "green_velocity"

    with (run / "history.csv").open(newline="", encoding="utf-8") as stream:
        best = min(csv.DictReader(stream), key=lambda row: float(row["val_clean_mse"]))
    assert int(best["step"]) == scores["best_step"]
    np.testing.assert_allclose(float(best["val_clean_mse"]), scores["best_validation_clean_mse"], rtol=1e-12)

    scale = config["scaling"].get("range", config["scaling"].get("yScale"))
    np.testing.assert_array_equal(scale, np.ptp(data["train"]["observed"], axis=(0, 1)))
    with np.load(run / "best_params.npz", allow_pickle=False) as params:
        assert sum(params[key].size for key in params.files) == config["parameters"]
        assert all(np.isfinite(params[key]).all() for key in params.files)

    test = data["test"]["clean"]
    warmup = manifest["warmup"]
    with np.load(run / "predictions.npz", allow_pickle=False) as raw:
        np.testing.assert_array_equal(raw["jacobian_states"], test.reshape(-1, 2))
        np.testing.assert_array_equal(raw["jacobian_true"], reference_jacobian.reshape(-1, 2, 2))
        np.testing.assert_array_equal(raw["windows_true"], windows(test))
        np.testing.assert_array_equal(raw["rollout_true"], test[:, :warmup + 100])
        jacobian_pred = raw["jacobian_pred"]
        jacobian_error = np.linalg.norm(jacobian_pred - raw["jacobian_true"]) / np.linalg.norm(raw["jacobian_true"])
        mse_10 = np.mean((raw["windows_pred"][:, warmup:] - raw["windows_true"][:, warmup:]) ** 2)
        mse_100 = np.mean((raw["rollout_pred"][:, warmup:] - raw["rollout_true"][:, warmup:]) ** 2)
    np.testing.assert_allclose(
        (mse_10, jacobian_error, mse_100),
        (scores["window_free_mse"], scores["jacobian_relative_frobenius_error"], scores["rollout_free_mse"]),
        rtol=1e-12, atol=0,
    )
    return dict(noise_percent=noise, model=model, state_mse_10=mse_10, state_mse_100=mse_100,
                jacobian_relative_percent=100 * jacobian_error, best_step=int(best["step"]),
                best_at_min=float(best["elapsed_seconds"]) / 60, training_min=scores["train_seconds"] / 60,
                stop_reason=scores["stop_reason"]), np.asarray(scale), jacobian_pred.reshape(reference_jacobian.shape)


def measure():
    basic, green = [], []
    for noise in (0, 5):
        data, manifest, data_hash = load_data(noise)
        test = data["test"]["clean"]
        if noise == 0:
            common_test = test
            reference_fn, _ = reference_functions(manifest)
            reference_jacobian = reference_fn(test.reshape(-1, 2)).reshape(*test.shape, 2)
            true_response, true_energy = propagate(select_paths(reference_jacobian), manifest["dt"])
        else:
            np.testing.assert_array_equal(test, common_test)

        for model in MODELS:
            run = ROOT / "runs" / f"noise{noise:02d}" / model
            stats, scale, predicted_jacobian = read_run(run, model, noise, data, manifest, data_hash, reference_jacobian)
            predicted_response, predicted_energy = propagate(select_paths(predicted_jacobian), manifest["dt"])
            for h in HORIZONS:
                error = predicted_response[h] - true_response[h]
                absolute = np.linalg.norm(error * (scale[None, :] / scale[:, None]), axis=(1, 2)).mean()
                relative = 100 * np.linalg.norm(error) / np.linalg.norm(true_response[h])
                green.append(dict(noise_percent=noise, model=model, step=h, energy_reference=true_energy[h],
                                  energy_prediction=predicted_energy[h], green_relative_physical_percent=relative,
                                  green_absolute_condition_scaled=absolute))
                if h == 10:
                    stats["green_absolute_10"] = absolute
            basic.append(stats)
            print(f"Verified FHN {noise}% {model}", flush=True)
    return basic, green


def write_csv(name, rows):
    with (ROOT / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def cell(value, best, fmt):
    formatted = format(value, fmt)
    return f"**{formatted}**" if best else formatted


def report(basic, green):
    keys = ("state_mse_10", "state_mse_100", "jacobian_relative_percent", "green_absolute_10")
    lines = ["# FHN seed 42 결과", "",
             "굵은 글씨는 같은 조건에서 가장 작은 오차 또는 참 평균 총에너지에 가장 가까운 값이다.",
             "에너지·상대오차·절대오차는 각각 독립적으로 순위를 매겼다. [실험 설정과 지표 정의](README.md)", "",
             "## 기본 지표", "",
             "| FHN 잡음 | 모델 | 10-step 상태 MSE | 100-step 상태 MSE | Jacobian 상대오차 (%) | 10-step Green 절대오차 |",
             "|---:|---|---:|---:|---:|---:|"]
    for noise in (0, 5):
        group = [row for row in basic if row["noise_percent"] == noise]
        best = {key: min(row[key] for row in group) for key in keys}
        for row in group:
            scores = [cell(row[key], row[key] == best[key], fmt)
                      for key, fmt in zip(keys, (".6g", ".6g", ",.2f", ",.5g"))]
            lines.append(f"| {noise}% | {row['model']} | " + " | ".join(scores) + " |")

    for noise in (0, 5):
        lines.extend(["", f"## Green 응답 · FHN {noise}%", "",
                      "각 칸은 예측 총에너지 / Green 상대오차 (%) / Green 절대오차 순서다.", "",
                      "| Step | 참 총에너지 | " + " | ".join(MODELS) + " |",
                      "|---:|---:|" + "---:|" * len(MODELS)])
        for h in HORIZONS:
            rows = [row for row in green if row["noise_percent"] == noise and row["step"] == h]
            energy = rows[0]["energy_reference"]
            closest = min(rows, key=lambda row: abs(row["energy_prediction"] - energy))
            relative = min(row["green_relative_physical_percent"] for row in rows)
            absolute = min(row["green_absolute_condition_scaled"] for row in rows)
            cells = [" / ".join((
                cell(row["energy_prediction"], row is closest, ",.5g"),
                cell(row["green_relative_physical_percent"], row["green_relative_physical_percent"] == relative, ",.2f"),
                cell(row["green_absolute_condition_scaled"], row["green_absolute_condition_scaled"] == absolute, ",.5g"),
            )) for row in rows]
            lines.append(f"| {h} | {energy:.5g} | " + " | ".join(cells) + " |")

    lines.extend(["", "## 학습과 체크포인트", "",
                  "| FHN 잡음 | 모델 | 선택 update | 선택까지 (분) | 총 학습 (분) | 종료 조건 |",
                  "|---:|---|---:|---:|---:|---|"])
    for row in basic:
        lines.append(f"| {row['noise_percent']}% | {row['model']} | {row['best_step']:,} | "
                     f"{row['best_at_min']:.2f} | {row['training_min']:.2f} | {row['stop_reason']} |")
    lines.extend(["", "## Green 응답 그래프", "", "![FHN Green 응답 비교](green.png)", ""])
    (ROOT / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")


def plot(green):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    columns = (("energy_prediction", "Integrated Green energy"),
               ("green_relative_physical_percent", "Green relative error (%)"),
               ("green_absolute_condition_scaled", "Green absolute error (scaled)"))
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.5), layout="constrained")
    for row, noise in zip(axes, (0, 5)):
        for ax, (key, title) in zip(row, columns):
            if key == "energy_prediction":
                ref = [r["energy_reference"] for r in green if r["noise_percent"] == noise and r["model"] == "JODE"]
                ax.plot(HORIZONS, ref, "k--", label="Reference")
            for model, marker in zip(MODELS, ("o", "s", "^", "d")):
                values = [r[key] for r in green if r["noise_percent"] == noise and r["model"] == model]
                ax.plot(HORIZONS, values, marker=marker, markersize=4, label=model)
            ax.set(xscale="log", yscale="log", title=f"FHN {noise}% · {title}", xlabel="Horizon (steps)")
            ax.set_xticks(HORIZONS, labels=[str(h) for h in HORIZONS])
            ax.grid(alpha=.24, which="both")
    axes[0, 0].legend(fontsize=8)
    fig.savefig(ROOT / "green.png", dpi=160)
    plt.close(fig)


def main():
    basic, green = measure()
    write_csv("basic_metrics.csv", basic)
    write_csv("green_metrics.csv", green)
    report(basic, green)
    plot(green)


if __name__ == "__main__":
    main()
