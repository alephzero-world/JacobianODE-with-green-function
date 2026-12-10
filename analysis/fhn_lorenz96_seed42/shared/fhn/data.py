"""Archived FHN data and analytic reference dynamics."""

from functools import partial
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def benchmark_dir(noise_percent):
    return ROOT / f"fhn_noise{noise_percent:02d}"


def load_data(noise_percent):
    import numpy as np

    data_dir = benchmark_dir(noise_percent) / "data"
    path = data_dir / f"fhn_noise_{noise_percent:02d}.npz"
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != manifest["files"][path.name]["sha256"]:
        raise ValueError(f"FHN data hash mismatch for {path.name}: {actual}")
    with np.load(path, allow_pickle=False) as archive:
        result = {}
        for split in ("train", "val", "test"):
            ids = archive[f"{split}_ids"]
            result[split] = {
                "ids": ids.copy(),
                "observed": archive["values"][ids].copy(),
                "clean": archive["clean_values"][ids].copy(),
            }
    return result, manifest, actual


def rhs(state, epsilon, a):
    import numpy as np

    state = np.asarray(state)
    x, y = state[..., 0], state[..., 1]
    return np.stack(((x - x**3 / 3 - y) / epsilon, x + a), axis=-1)


def jacobian(state, epsilon, a):
    import numpy as np

    state = np.asarray(state)
    x = state[..., 0]
    result = np.zeros((*state.shape[:-1], 2, 2), dtype=np.result_type(state.dtype, float))
    result[..., 0, 0] = (1 - x**2) / epsilon
    result[..., 0, 1] = -1 / epsilon
    result[..., 1, 0] = 1
    return result


def reference_functions(manifest):
    parameters = dict(epsilon=manifest["epsilon"], a=manifest["a"])
    return partial(jacobian, **parameters), partial(rhs, **parameters)


def windows(values, length=25, stride=25):
    import numpy as np

    return np.stack([
        trajectory[start:start + length]
        for trajectory in values
        for start in range(0, len(trajectory) - length + 1, stride)
    ])


def fit_tau_rms_scaling(train, dt):
    """Match the TS-JODE archive's full-trajectory reflected-DFT statistic."""
    import numpy as np

    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("The observation interval must be positive and finite")
    trajectories = train["observed"]
    samples = np.concatenate((trajectories, trajectories[:, -2:0:-1]), axis=1)
    count = samples.shape[1]
    coefficients = np.fft.fft(samples, axis=1) / count
    omega = 2 * np.pi * np.fft.fftfreq(count, d=dt)
    energy = count * dt * np.sum(np.abs(coefficients)**2 * omega[None, :, None]**2, axis=1)
    energy *= 0.5  # The reflected period traverses the observed interval twice.
    if not np.isfinite(energy).all() or (energy <= 0).any():
        raise ValueError("Every trajectory channel must have positive, finite derivative energy")
    duration = (trajectories.shape[1] - 1) * dt
    tau = np.ptp(trajectories, axis=1) / np.sqrt(energy / duration)
    tau_mean = tau.mean(axis=0)
    ranges = np.ptp(trajectories, axis=(0, 1))
    output_scale = ranges / tau_mean
    if not np.isfinite(output_scale).all() or (output_scale <= 0).any():
        raise ValueError("Every output scale must be positive and finite")
    return {
        "estimator": "DFT derivative energy with endpoint reflection",
        "dt": dt,
        "trajectory_duration": duration,
        "split_counts": {"train": len(train["ids"])},
        "tau_rms_mean": tau_mean.tolist(),
        "training_range": ranges.tolist(),
        "output_row_scale": output_scale.tolist(),
        "trajectories": [
            {"id": int(trajectory_id), "split": "train", "tau_rms": values.tolist()}
            for trajectory_id, values in zip(train["ids"], tau, strict=True)
        ],
    }
