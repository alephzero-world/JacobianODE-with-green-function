"""Known dynamics and trajectory-level data splitting; no learned-model code."""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp


def rhs(state: np.ndarray, mu: float) -> np.ndarray:
    state = np.asarray(state)
    x, v = state[..., 0], state[..., 1]
    return np.stack((v, mu * (1 - x**2) * v - x), axis=-1)


def jacobian(state: np.ndarray, mu: float) -> np.ndarray:
    state = np.asarray(state)
    x, v = state[..., 0], state[..., 1]
    jac = np.zeros((*state.shape[:-1], 2, 2), dtype=np.result_type(state.dtype, float))
    jac[..., 0, 1] = 1
    jac[..., 1, 0] = -2 * mu * x * v - 1
    jac[..., 1, 1] = mu * (1 - x**2)
    return jac


def generate_data(cfg: dict) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Use adaptive Radau, observing its solution on a fixed, uniform time grid."""
    rng = np.random.default_rng(cfg["seed"])
    n = cfg["n_train"] + cfg["n_val"] + cfg["n_test"]
    initial = rng.uniform([-2.5, -1.5], [2.5, 1.5], size=(n, 2))
    times = np.arange(round(cfg["t_end"] / cfg["dt"]) + 1) * cfg["dt"]
    values = []
    for state in initial:
        sol = solve_ivp(
            lambda t, s: rhs(s, cfg["mu"]), (0, times[-1]), state,
            method="Radau", t_eval=times, jac=lambda t, s: jacobian(s, cfg["mu"]),
            rtol=1e-9, atol=1e-11,
        )
        if not sol.success or sol.y.shape[1] != len(times) or not np.isfinite(sol.y).all():
            raise RuntimeError(f"Ground-truth integration failed: {sol.message}")
        values.append(sol.y.T)
    # Split entire trajectories before extracting overlapping windows.
    ids = rng.permutation(n)
    splits = {
        "train": ids[:cfg["n_train"]],
        "val": ids[cfg["n_train"]:cfg["n_train"] + cfg["n_val"]],
        "test": ids[cfg["n_train"] + cfg["n_val"]:],
    }
    return times, np.stack(values), splits


def make_windows(values: np.ndarray, length: int, stride: int) -> np.ndarray:
    starts = range(0, values.shape[1] - length + 1, stride)
    windows = [traj[start:start + length] for traj in values for start in starts]
    if not windows:
        raise ValueError("Trajectory length must be at least seq_length.")
    return np.stack(windows)
