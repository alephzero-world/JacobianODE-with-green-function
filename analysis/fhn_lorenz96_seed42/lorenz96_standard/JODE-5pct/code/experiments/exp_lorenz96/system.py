"""Lorenz 96 12D benchmark using the JacobianODE paper's §D.1 protocol."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.integrate import solve_ivp

from experiments.exp13_converged_quadrature.common import digest, read, write
from experiments.exp_gpu_pilot.time_scaling import _fit_time_scaling, fit_tau_rms_scaling


DIM = 12
FORCING = 8.0
# Lorenz96Small metadata, upstream JacobianODE revision d03bada.
PERIOD = 1.7937219730941705
TIMES = np.linspace(0, 12 * PERIOD, 1200)
SPLITS = {"train": 26, "val": 6, "test": 8}
DATA_SEED = 20261114
NOISE_SEED = 20261115
SOLVER = {"method": "Radau", "rtol": 1e-9, "atol": 1e-11}


def rhs(x):
    return (np.roll(x, -1, axis=-1) - np.roll(x, 2, axis=-1)) * np.roll(x, 1, axis=-1) - x + FORCING


def jacobian(x):
    rows = np.arange(DIM)
    matrix = np.zeros((*x.shape[:-1], DIM, DIM), dtype=x.dtype)
    previous = np.roll(x, 1, axis=-1)
    matrix[..., rows, rows] = -1
    matrix[..., rows, (rows + 1) % DIM] = previous
    matrix[..., rows, (rows - 2) % DIM] = -previous
    matrix[..., rows, (rows - 1) % DIM] = np.roll(x, -1, axis=-1) - np.roll(x, 2, axis=-1)
    return matrix


def prepare(directory):
    if directory.exists():
        return
    directory.parent.mkdir(parents=True, exist_ok=True)
    initial = np.random.default_rng(DATA_SEED).normal(0, 0.2, size=(sum(SPLITS.values()), DIM))
    np.testing.assert_allclose(
        jacobian(initial[0]),
        np.column_stack([(rhs(initial[0] + dx) - rhs(initial[0] - dx)) / 2e-5
                         for dx in 1e-5 * np.eye(DIM)]),
        atol=1e-8, rtol=1e-8,
    )
    trajectories = []
    for state in initial:
        solution = solve_ivp(lambda _, x: rhs(x), (0, TIMES[-1]), state, t_eval=TIMES,
                             jac=lambda _, x: jacobian(x), **SOLVER)
        if not solution.success:
            raise RuntimeError(solution.message)
        trajectories.append(solution.y.T)
    values = np.stack(trajectories)
    ids = np.split(np.arange(len(values)), np.cumsum(list(SPLITS.values()))[:-1])
    with TemporaryDirectory(dir=directory.parent) as temporary:
        stage = Path(temporary) / "dataset"
        stage.mkdir()
        path = stage / "lorenz96.npz"
        np.savez_compressed(path, times=TIMES, values=values,
                            **{f"{k}_ids": v for k, v in zip(SPLITS, ids)})
        write(stage / "manifest.json", dict(
            benchmark="lorenz96", source="JacobianODE §D.1, local Radau simulation",
            dimension=DIM, forcing=FORCING, tau=PERIOD, t_end=float(TIMES[-1]),
            dt=float(TIMES[1] - TIMES[0]), warmup=15, forecast_steps=10, window_stride=25,
            trajectory_shape=list(values.shape), split_counts=SPLITS, data_seed=DATA_SEED,
            initial_distribution="Independent N(0, 0.2^2) per coordinate", solver=SOLVER,
            data_file=path.name, data_sha256=digest(path),
        ))
        stage.rename(directory)


def load(directory, *, noise_percent):
    if noise_percent not in (0, 5):
        raise ValueError("Lorenz 96 batch supports 0% and 5% observation noise")
    manifest = read(directory / "manifest.json")
    path = directory / manifest["data_file"]
    data_hash = digest(path)
    if data_hash != manifest["data_sha256"] or manifest["benchmark"] != "lorenz96":
        raise ValueError(f"Lorenz 96 dataset manifest mismatch: {path}")
    with np.load(path, allow_pickle=False) as archive:
        clean = archive["values"]
        ids = {key: archive[f"{key}_ids"] for key in SPLITS}
        if (clean.shape != (40, len(TIMES), DIM) or not np.isfinite(clean).all()
                or not np.array_equal(archive["times"], TIMES)
                or {key: len(v) for key, v in ids.items()} != SPLITS
                or not np.array_equal(np.sort(np.concatenate(list(ids.values()))), np.arange(40))):
            raise ValueError(f"Lorenz 96 grid or split mismatch: {path}")
    power = float(np.mean(np.sum(clean[ids["train"]] ** 2, axis=-1)))
    sigma = noise_percent / 100 * np.sqrt(power / DIM)
    observed = clean if not sigma else clean + sigma * np.random.default_rng(NOISE_SEED).standard_normal(clean.shape)
    observed_hash = hashlib.sha256(observed.astype("<f8", copy=False).tobytes()).hexdigest()
    if sigma:
        data_hash = hashlib.sha256(bytes.fromhex(data_hash) + bytes.fromhex(observed_hash)).hexdigest()
    manifest = dict(manifest, noise_percent=noise_percent, noise_seed=NOISE_SEED,
                    noise_signal_power_train=power, noise_std_per_coordinate=float(sigma),
                    clean_data_sha256=manifest["data_sha256"], observed_sha256=observed_hash,
                    data_sha256=data_hash)
    data = {key: {"ids": indices, "clean": clean[indices], "observed": observed[indices]}
            for key, indices in ids.items()}
    return data, manifest, data_hash


def fit_tau_eff_scaling(data, dt, *, estimator="linear"):
    """Fit output time scales from whole clean trajectories in all three splits."""
    return _fit_time_scaling({split: data[split] for split in SPLITS}, dt, estimator, "tau_eff")
