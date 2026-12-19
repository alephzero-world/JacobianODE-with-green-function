"""Physical-unit predictions and Jacobians, with independently recomputable raw arrays."""
import numpy as np
from .common import write


def json_metric(value):
    value = np.asarray(value)
    return np.where(np.isfinite(value), value.astype(object), None).tolist()


def metrics(arrays,w=15):
    z = arrays
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        windows = (z["windows_pred"][:, w:] - z["windows_true"][:, w:]) ** 2
        rollout = (z["rollout_pred"][:, w:] - z["rollout_true"][:, w:]) ** 2
        window_mse = json_metric(windows.mean())
        rollout_mse = json_metric(rollout.mean())
        result = dict(
            window_free_mse=window_mse,
            window_status="finite" if window_mse is not None else "nonfinite",
            nonfinite_test_windows=int(np.count_nonzero(~np.isfinite(windows).all(axis=(1, 2)))),
            test_windows=len(windows),
            state_mse_by_coordinate=json_metric(windows.mean(axis=(0, 1))),
            rollout_free_mse=rollout_mse,
            rollout_status="finite" if rollout_mse is not None else "nonfinite",
            nonfinite_test_rollouts=int(np.count_nonzero(~np.isfinite(rollout).all(axis=(1, 2)))),
            test_rollouts=len(rollout),
        )
        if "jacobian_true" in z:
            jacobian_error = z["jacobian_pred"] - z["jacobian_true"]
            result.update(
                jacobian_relative_frobenius_error=json_metric(
                    np.linalg.norm(jacobian_error) / np.linalg.norm(z["jacobian_true"])
                ),
                jacobian_mean_frobenius_error=json_metric(np.linalg.norm(jacobian_error, axis=(-2, -1)).mean()),
                jacobian_mse_by_entry=json_metric((jacobian_error ** 2).mean(axis=0)),
                vector_field_anchor_mse=json_metric(((z["vector_field_pred"] - z["vector_field_true"]) ** 2).mean()),
            )
        return result


def consistency(backend,batches,folder):
    if backend.arm!='jacobianode':return None
    import torch
    from experiments.exp09_stable_consistency.consistency import derivative
    from experiments.exp05_fhn.system import jacobian
    cfg=backend.cfg;selected=batches;positions=[19,24]
    anchors=np.repeat(selected[:,14,None],2,axis=1).reshape(-1,2);queries=selected[:,positions].reshape(-1,2)
    a=torch.tensor(anchors,dtype=torch.float64);q=torch.tensor(queries,dtype=torch.float64)
    pieces=[derivative(backend.model,a[i:i+64],q[i:i+64],cfg['line_gauss_points'],kind='gauss') for i in range(0,len(q),64)]
    reconstructed=torch.cat(pieces).numpy()
    with torch.no_grad():direct=backend.model(q).reshape(-1,2,2).numpy()
    truth=jacobian(queries,cfg['epsilon'],cfg['a']);den=np.linalg.norm(direct)
    result=dict(consistency_relative_error=float(np.linalg.norm(reconstructed-direct)/den) if den>0 else None,
        reconstructed_jacobian_relative_true_error=float(np.linalg.norm(reconstructed-truth)/np.linalg.norm(truth)),
        direct_jacobian_relative_true_error=float(np.linalg.norm(direct-truth)/np.linalg.norm(truth)),
        fixed_context=True,query_positions=positions,query_count=len(q),diagnostic_only=True)
    np.savez_compressed(folder/'consistency.npz',anchors=anchors,queries=queries,direct=direct,reconstructed=reconstructed,truth=truth)
    write(folder/'consistency.json',result);return result


def evaluate(backend,values,batches,folder):
    from .learning import predict_windows
    from experiments.exp05_fhn.system import rhs,jacobian
    cfg=backend.cfg;prediction=predict_windows(backend,batches);points=values.reshape(-1,2)
    _,estimated=backend.field_and_jacobian(points)
    anchors=[]
    for i in range(0,len(batches),cfg['batch_size']):anchors.append(backend.anchors(batches[i:i+cfg['batch_size']]))
    anchors=np.concatenate(anchors)
    prefix=np.zeros((len(values),115,2));prefix[:,:15]=values[:,:15]
    rollout_error=None
    try:rollout=predict_windows(backend,prefix,require_finite=False)
    except (RuntimeError,FloatingPointError,AssertionError) as exc:
        rollout=np.full_like(prefix,np.nan);rollout_error=str(exc)
    arrays=dict(windows_true=batches,windows_pred=prediction,rollout_true=values[:,:115],rollout_pred=rollout,
        jacobian_states=points,jacobian_true=jacobian(points,cfg['epsilon'],cfg['a']),jacobian_pred=estimated,
        vector_field_true=rhs(batches[:,14],cfg['epsilon'],cfg['a']),vector_field_pred=anchors)
    required=('windows_pred','jacobian_pred','vector_field_pred')
    if not all(np.isfinite(arrays[key]).all() for key in required):raise FloatingPointError('Nonfinite primary evaluation')
    np.savez_compressed(folder/'predictions.npz',**arrays)
    con=consistency(backend,batches,folder)
    return dict(**metrics(arrays),rollout_error=rollout_error,test_windows=len(batches),test_trajectories=len(values),
        jacobian_states=len(points),consistency=con,evaluation_units='original physical units')
