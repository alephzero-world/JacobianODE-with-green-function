"""Physical-coordinate metrics for the archived FHN comparison."""

import numpy as np


def metrics(arrays, w=15):
    window_error = arrays["windows_pred"][:, w:] - arrays["windows_true"][:, w:]
    jacobian_true = arrays["jacobian_true"]
    jacobian_error = arrays["jacobian_pred"] - jacobian_true
    field_error = arrays["vector_field_pred"] - arrays["vector_field_true"]
    rollout_finite = bool(np.isfinite(arrays["rollout_pred"]).all())
    rollout_error = arrays["rollout_pred"][:, w:] - arrays["rollout_true"][:, w:]
    return dict(
        window_free_mse=float(np.mean(window_error**2)),
        state_mse_by_coordinate=np.mean(window_error**2, axis=(0, 1)).tolist(),
        jacobian_relative_frobenius_error=float(
            np.linalg.norm(jacobian_error) / np.linalg.norm(jacobian_true)
        ),
        jacobian_mean_frobenius_error=float(np.linalg.norm(jacobian_error, axis=(-2, -1)).mean()),
        jacobian_mse_by_entry=np.mean(jacobian_error**2, axis=0).tolist(),
        vector_field_anchor_mse=float(np.mean(field_error**2)),
        rollout_free_mse=float(np.mean(rollout_error**2)) if rollout_finite else None,
        rollout_status="finite" if rollout_finite else "nonfinite",
    )
