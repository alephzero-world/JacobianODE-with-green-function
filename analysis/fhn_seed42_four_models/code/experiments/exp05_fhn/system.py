"""Analytical FHN dynamics and trajectory-level truth data; no learned model.

epsilon * dx/dt = x - x**3/3 - y; dy/dt = x + a.
The time coordinate is the model's slow-time convention throughout.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

from experiments.exp01_vanderpol.system import make_windows


def rhs(state: np.ndarray, epsilon: float = 0.01, a: float = 0.5) -> np.ndarray:
    state = np.asarray(state)
    x, y = state[..., 0], state[..., 1]
    return np.stack(((x - x**3 / 3 - y) / epsilon, x + a), axis=-1)


def jacobian(state: np.ndarray, epsilon: float = 0.01, a: float = 0.5) -> np.ndarray:
    state = np.asarray(state)
    x = state[..., 0]
    result = np.zeros((*state.shape[:-1], 2, 2), dtype=np.result_type(state.dtype, float))
    result[..., 0, 0] = (1 - x**2) / epsilon
    result[..., 0, 1] = -1 / epsilon
    result[..., 1, 0] = 1
    return result


def generate_data(cfg: dict) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Sample adaptive Radau solutions, splitting trajectories before windows.

    Default initial states are uniform in [-2,2] x [-1,1]. All initial states,
    including transient states, remain in the returned data. Only the separate
    FFT pilot discards its initial fraction for timescale estimation.
    """
    epsilon, a = float(cfg["epsilon"]), float(cfg["a"])
    dt, t_end = float(cfg["dt"]), float(cfg["t_end"])
    if not np.isfinite([epsilon, a, dt, t_end]).all() or min(epsilon, dt, t_end) <= 0:
        raise ValueError("epsilon, dt and t_end must be finite and positive; a must be finite")
    intervals = round(t_end / dt)
    if not np.isclose(intervals * dt, t_end, rtol=0, atol=1e-9):
        raise ValueError("t_end must be an integer multiple of observation dt")
    counts = [cfg[key] for key in ("n_train", "n_val", "n_test")]
    if any(type(count) is not int or count <= 0 for count in counts):
        raise ValueError("Trajectory split counts must be positive integers")
    low = np.asarray(cfg.get("initial_low", [-2.0, -1.0]), dtype=float)
    high = np.asarray(cfg.get("initial_high", [2.0, 1.0]), dtype=float)
    if low.shape != (2,) or high.shape != (2,) or not np.isfinite([low, high]).all() or np.any(high <= low):
        raise ValueError("initial_low/high must be finite ordered two-coordinate bounds")
    rng = np.random.default_rng(cfg["seed"])
    normal_std = cfg.get("initial_normal_std")
    if normal_std is None:
        initial_states = rng.uniform(low, high, size=(sum(counts), 2))
    else:
        if not np.isfinite(normal_std) or normal_std <= 0:
            raise ValueError("initial_normal_std must be finite and positive")
        initial_states = rng.normal(0.0, normal_std, size=(sum(counts), 2))
    times = np.arange(intervals + 1) * dt
    values = []
    for initial in initial_states:
        solution = solve_ivp(
            lambda t, z: rhs(z, epsilon, a), (0, times[-1]), initial,
            method="Radau", t_eval=times,
            jac=lambda t, z: jacobian(z, epsilon, a), rtol=1e-9, atol=1e-11,
        )
        if not solution.success or solution.y.shape != (2, len(times)) or not np.isfinite(solution.y).all():
            raise RuntimeError(f"FHN truth integration failed: {solution.message}")
        values.append(solution.y.T)
    ids = rng.permutation(sum(counts))
    n_train, n_val, _ = counts
    splits = {"train": ids[:n_train], "val": ids[n_train:n_train + n_val],
              "test": ids[n_train + n_val:]}
    return times, np.stack(values), splits
