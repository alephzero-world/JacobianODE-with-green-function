"""Training trajectory time scales for Jacobian row scaling."""

import numpy as np


def fit_tau_rms_scaling(train, dt):
    """Average each training trajectory's range divided by its RMS velocity."""
    return _fit_time_scaling({"train": train}, dt, "reflected_dft", "tau_rms", source="observed")


def _fit_time_scaling(data, dt, estimator, measure, *, source="clean"):
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("The observation interval must be positive and finite")
    trajectories = np.concatenate([split[source] for split in data.values()])
    if estimator == "linear":
        # The piecewise-linear interpolant has constant slope on each observed interval.
        energy = np.sum(np.diff(trajectories, axis=1) ** 2, axis=1) / dt
        method = "piecewise-linear derivative energy over each whole trajectory"
    elif estimator in ("reflected_dft", "direct_dft"):
        reflected = estimator == "reflected_dft"
        samples = trajectories
        if reflected:
            # The reversed interior completes a period without duplicating either endpoint.
            samples = np.concatenate([samples, samples[:, -2:0:-1]], axis=1)
        count = samples.shape[1]
        coefficients = np.fft.fft(samples, axis=1) / count
        omega = 2 * np.pi * np.fft.fftfreq(count, d=dt)
        energy = count * dt * np.sum(np.abs(coefficients) ** 2 * omega[None, :, None] ** 2, axis=1)
        if reflected:
            energy *= 0.5  # The extended period traverses the observed interval twice.
        method = ("DFT derivative energy with endpoint reflection" if reflected
                  else "DFT derivative energy with direct periodic extension")
    else:
        raise ValueError(f"Unknown effective-transition-time estimator: {estimator!r}")
    if not np.isfinite(energy).all() or (energy <= 0).any():
        raise ValueError("Every trajectory channel must have positive, finite derivative energy")
    duration = (trajectories.shape[1] - 1) * dt
    span = np.ptp(trajectories, axis=1)
    if measure == "tau_rms":
        tau = span / np.sqrt(energy / duration)
    else:
        tau = 2 * span**2 / energy
    tau_mean = tau.mean(axis=0)
    ranges = np.ptp(data["train"]["observed"], axis=(0, 1))
    output_scale = ranges / tau_mean
    if not np.isfinite(output_scale).all() or (output_scale <= 0).any():
        raise ValueError("Every output scale must be positive and finite")
    return {
        "estimator": method,
        "dt": dt,
        "trajectory_duration": duration,
        "split_counts": {split: len(values["ids"]) for split, values in data.items()},
        f"{measure}_mean": tau_mean.tolist(),
        "training_range": ranges.tolist(),
        "output_row_scale": output_scale.tolist(),
        "trajectories": [
            {"id": int(trajectory_id), "split": split, measure: values.tolist()}
            for (split, trajectory_id), values in zip(
                ((split, trajectory_id) for split, values in data.items() for trajectory_id in values["ids"]),
                tau,
                strict=True,
            )
        ],
    }
