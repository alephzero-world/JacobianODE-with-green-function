"""Generate a 12D Lorenz-96 variant with smooth 20:1 channel time scales."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT / "analysis" / "lorenz96_multiscale_measured20x_20261206" / "dataset_dt001"
DIM = 12
FORCING = 8.0
# Calibrated against the measured training-set channel autocorrelation times.
TIME_SCALE_RATIO = 30.0
PERIOD = 1.7937219730941705
T_END = 12 * PERIOD
DT = 0.0005
EXPORT_EVERY = 2
TIMES = np.arange(round(T_END / DT) + 1, dtype=np.float64) * DT
SPLITS = {"train": 26, "val": 6, "test": 8}
DATA_SEED = 20261114
SOLVER = {"method": "RK4", "dt": DT}

# Smooth around the periodic ring while spanning exactly [1/20, 1].
PHASE = 2 * np.pi * np.arange(DIM) / DIM
TAU = TIME_SCALE_RATIO ** (-(1 + np.sin(PHASE)) / 2)
RATES = 1 / TAU


def rhs(x):
    base = (np.roll(x, -1, axis=-1) - np.roll(x, 2, axis=-1)) * np.roll(x, 1, axis=-1) - x + FORCING
    return RATES * base


def jacobian(x):
    rows = np.arange(DIM)
    previous = np.roll(x, 1, axis=-1)
    matrix = np.zeros((*x.shape[:-1], DIM, DIM), dtype=x.dtype)
    matrix[..., rows, rows] = -1
    matrix[..., rows, (rows + 1) % DIM] = previous
    matrix[..., rows, (rows - 2) % DIM] = -previous
    matrix[..., rows, (rows - 1) % DIM] = np.roll(x, -1, axis=-1) - np.roll(x, 2, axis=-1)
    return matrix * RATES[:, None]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def rk4_step(x, dt):
    k1 = rhs(x)
    k2 = rhs(x + 0.5 * dt * k1)
    k3 = rhs(x + 0.5 * dt * k2)
    k4 = rhs(x + dt * k3)
    return x + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)


def check_rk4_step():
    state = np.random.default_rng(DATA_SEED + 1).normal(0, 0.2, size=DIM)
    coarse = state.copy()
    fine = state.copy()
    for _ in range(20):
        coarse = rk4_step(coarse, DT)
        fine = rk4_step(rk4_step(fine, DT / 2), DT / 2)
    np.testing.assert_allclose(coarse, fine, atol=2e-7, rtol=1e-5)


def channel_efold_times(values, train_ids, sample_dt):
    # Estimate each channel's e-folding time from training trajectories after a transient.
    burn = round(5.0 / sample_dt)
    samples = values[train_ids, burn:]
    n = samples.shape[1]
    nfft = 1 << (2 * n - 1).bit_length()
    channel_times = []
    for channel in range(DIM):
        acfs = []
        for trajectory in samples[:, :, channel]:
            centered = trajectory - trajectory.mean()
            spectrum = np.fft.rfft(centered, n=nfft)
            acf = np.fft.irfft(spectrum * spectrum.conj(), n=nfft)[:n]
            acf /= acf[0]
            acfs.append(acf)
        mean_acf = np.mean(acfs, axis=0)
        crossed = np.flatnonzero(mean_acf <= np.exp(-1))
        channel_times.append(float(crossed[0] * sample_dt) if crossed.size else None)
    finite_times = [value for value in channel_times if value is not None and value > 0]
    ratio = max(finite_times) / min(finite_times) if len(finite_times) == DIM else None
    return channel_times, ratio


def prepare():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite existing dataset: {OUTPUT}")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    probe = np.random.default_rng(DATA_SEED).normal(0, 0.2, size=DIM)
    eps = 1e-6
    numerical = np.column_stack([
        (rhs(probe + eps * eye) - rhs(probe - eps * eye)) / (2 * eps)
        for eye in np.eye(DIM)
    ])
    np.testing.assert_allclose(jacobian(probe), numerical, atol=1e-7, rtol=1e-7)

    check_rk4_step()
    initial = np.random.default_rng(DATA_SEED).normal(0, 0.2, size=(sum(SPLITS.values()), DIM))
    values = np.empty((len(initial), len(TIMES), DIM), dtype=np.float64)
    values[:, 0] = initial
    states = initial.copy()
    for step in range(1, len(TIMES)):
        states = rk4_step(states, DT)
        if not np.isfinite(states).all():
            raise FloatingPointError(f"Nonfinite state at output step {step}")
        values[:, step] = states
        if step % 5000 == 0:
            print(f"generated {step}/{len(TIMES)-1} time steps for {len(initial)} trajectories", flush=True)
    ids = np.split(np.arange(len(values)), np.cumsum(list(SPLITS.values()))[:-1])
    sample_dt = DT * EXPORT_EVERY
    sampled_times = TIMES[::EXPORT_EVERY]
    sampled_values = values[:, ::EXPORT_EVERY]
    with TemporaryDirectory(dir=OUTPUT.parent) as temporary:
        stage = Path(temporary) / "dataset"
        stage.mkdir()
        data_path = stage / "lorenz96_multiscale_20x.npz"
        np.savez_compressed(
            data_path, times=sampled_times, values=sampled_values,
            **{f"{key}_ids": value for key, value in zip(SPLITS, ids)},
        )
        efold_times, measured_ratio = channel_efold_times(sampled_values, ids[0], sample_dt)
        manifest = {
            "benchmark": "lorenz96_multiscale_20x",
            "description": "12D channel-wise time-scaled Lorenz-96; not the canonical two-level L96 model",
            "equation": "dx_i/dt = rate_i * ((x_{i+1}-x_{i-2})*x_{i-1} - x_i + F), periodic i",
            "dimension": DIM,
            "forcing": FORCING,
            "rate_coefficient_ratio": TIME_SCALE_RATIO,
            "target_measured_fast_slow_ratio": 20.0,
            "time_scale_tau": TAU.tolist(),
            "rate": RATES.tolist(),
            "periodic_phase": PHASE.tolist(),
            "dt": sample_dt,
            "integration_dt": DT,
            "output_every_integration_steps": EXPORT_EVERY,
            "t_end": float(sampled_times[-1]),
            "sample_count_per_trajectory": int(len(sampled_times)),
            "warmup_steps": 270,
            "forecast_steps": 180,
            "window_stride": 448,
            "rollout_steps": 1800,
            "jacobian_eval_stride": 18,
            "trajectory_shape": list(sampled_values.shape),
            "split_counts": SPLITS,
            "data_seed": DATA_SEED,
            "initial_distribution": "Independent N(0, 0.2^2) per coordinate",
            "transient_removed_for_timescale_diagnostic": 5.0,
            "timescale_diagnostic": "first e-folding lag of mean training-set channel autocorrelation",
            "measured_channel_efold_times": efold_times,
            "measured_fast_slow_ratio": measured_ratio,
            "solver": SOLVER,
            "data_file": data_path.name,
            "data_sha256": digest(data_path),
        }
        (stage / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        stage.rename(OUTPUT)
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    prepare()
