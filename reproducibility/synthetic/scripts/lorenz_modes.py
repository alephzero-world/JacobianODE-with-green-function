"""Compare stable initial decay subspaces on common clean Lorenz-96 reference paths."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.linalg import expm


MODELS = ("JODE", "sJODE", "gJODE", "SPIN", "TS-JODE")
LEADS = (1, 5, 10, 20, 50, 100, 200)
STARTS = (100, 500, 900)
DT = 0.017952179880842408
EIGEN_TOL = 1e-8
ORIGINS = tuple((i, k) for i in range(8) for k in STARTS)


def load_model(path):
    """Read the published clean-test layout in trajectory-major order."""
    with np.load(path, allow_pickle=False) as arrays:
        states = arrays["jacobian_states"].reshape(8, 1200, 12)
        truth = arrays["jacobian_true"].reshape(8, 1200, 12, 12)
        estimate = arrays["jacobian_pred"].reshape(truth.shape)
    if not all(np.isfinite(a).all() for a in (states, truth, estimate)):
        raise ValueError(f"Non-finite clean-test arrays in {path}")
    return states, truth, estimate


def local_decay_bases(jacobians):
    modes = {"fast": [], "slow": []}
    for jacobian in jacobians:
        values, vectors = np.linalg.eig(jacobian)
        stable = np.flatnonzero((values.real < -EIGEN_TOL) & (values.imag >= -EIGEN_TOL))
        ordered = stable[np.argsort(values[stable].real)]
        if len(ordered) < 2 or values[ordered[-1]].real - values[ordered[0]].real <= EIGEN_TOL:
            raise ValueError("Fast and slow stable decay rates are not separated at a common origin")
        for mode, k in (("fast", ordered[0]), ("slow", ordered[-1])):
            parts = [vectors[:, k].real]
            if abs(values[k].imag) > EIGEN_TOL:
                parts.append(vectors[:, k].imag)
            basis, triangular = np.linalg.qr(np.stack(parts, axis=1))
            if np.min(abs(np.diag(triangular))) <= EIGEN_TOL:
                raise ValueError("The real basis of the local mode is numerically rank deficient")
            restricted = basis.T @ jacobian @ basis
            np.testing.assert_allclose(jacobian @ basis, basis @ restricted, atol=1e-8)
            modes[mode].append((values[k], basis))
    return modes


def path_matrices(jacobians):
    return np.stack([jacobians[i, k:k + max(LEADS) + 1] for i, k in ORIGINS])


def small_step_expm(matrix):
    """Evaluate batched small midpoint updates, with an exact-expm fallback."""
    if np.linalg.norm(matrix, ord=np.inf, axis=(-2, -1)).max() > .25:
        return expm(matrix)
    term = np.broadcast_to(np.eye(matrix.shape[-1]), matrix.shape).copy()
    result = term.copy()
    for degree in range(1, 13):
        term = term @ matrix / degree
        result += term
    return result


def propagate(paths, fine_substeps):
    """Compute fine and nested coarse ordered products of midpoint updates."""
    coarse_substeps = fine_substeps // 2
    coarse = np.broadcast_to(np.eye(12), (len(paths), 12, 12)).copy()
    fine = coarse.copy()
    fractions = (np.arange(fine_substeps) + .5) / fine_substeps
    coarse_fractions = (np.arange(coarse_substeps) + .5) / coarse_substeps
    endpoints = {}
    for step in range(max(LEADS)):
        left = paths[:, step]
        delta = paths[:, step + 1] - left
        updates = left[None] + fractions[:, None, None, None] * delta
        coarse_updates = left[None] + coarse_fractions[:, None, None, None] * delta
        updates *= DT / fine_substeps
        coarse_updates *= DT / coarse_substeps
        if step in (0, 99, 199):
            probe = updates[[0, -1], :4]
            np.testing.assert_allclose(small_step_expm(probe), expm(probe), rtol=1e-12, atol=1e-13)
        for factor in small_step_expm(updates):
            fine = factor @ fine
        for factor in small_step_expm(coarse_updates):
            coarse = factor @ coarse
        if step + 1 in LEADS:
            endpoints[step + 1] = (fine.copy(), coarse.copy())
    return endpoints


def response_gain(matrices, modes):
    return np.asarray([np.linalg.norm(matrix @ basis) / np.sqrt(basis.shape[1])
                       for matrix, (_, basis) in zip(matrices, modes, strict=True)])


def verify_published(name, physical_summary, published_csv):
    with published_csv.open(newline="", encoding="utf-8-sig") as stream:
        rows = {(r["model"], int(r["horizon_steps"])): float(r["green_relative_frobenius_error_percent"])
                for r in csv.DictReader(stream) if r["benchmark"] == "Lorenz-96 기본"}
    for k, value in physical_summary.items():
        np.testing.assert_allclose(value, rows[name, k], rtol=1e-9, atol=1e-10)


def assess(model, estimated, true, modes, factor, substeps):
    points, summary, physical = [], [], {}
    for lead in LEADS:
        pred, coarse_pred = estimated[lead]
        ref, coarse_ref = true[lead]
        physical[lead] = 100 * np.linalg.norm(pred - ref) / np.linalg.norm(ref)
        for mode, bases in modes.items():
            true_gain = response_gain(ref * factor, bases)
            pred_gain = response_gain(pred * factor, bases)
            absolute = response_gain((pred - ref) * factor, bases)
            coarse = response_gain((coarse_pred - coarse_ref) * factor, bases)
            norm_true = np.linalg.norm(true_gain)
            if norm_true <= 0 or not np.isfinite(absolute).all():
                raise FloatingPointError(f"Invalid {mode} response in {model}")
            relative = 100 * np.linalg.norm(absolute) / norm_true
            coarse_relative = 100 * np.linalg.norm(coarse) / np.linalg.norm(response_gain(coarse_ref * factor, bases))
            identifier = dict(model=model, horizon_steps=lead, mode=mode)
            summary.append(dict(**identifier, origins=len(bases), mean_absolute_error=absolute.mean(),
                                pooled_relative_error_percent=relative, mean_true_gain=true_gain.mean(),
                                mean_predicted_gain=pred_gain.mean(), substeps=substeps,
                                max_substep_error_change=np.max(abs(absolute - coarse)),
                                mean_abs_refinement_change=abs(absolute.mean() - coarse.mean()),
                                relative_refinement_change_pp=abs(relative - coarse_relative)))
            for j, ((i, k), (eigenvalue, basis)) in enumerate(zip(ORIGINS, bases, strict=True)):
                points.append(dict(**identifier, trajectory=i, start_index=k, damping_rate=-eigenvalue.real,
                                   oscillation_rate=abs(eigenvalue.imag), dimension=basis.shape[1],
                                   true_gain=true_gain[j], predicted_gain=pred_gain[j], absolute_error=absolute[j]))
    return summary, points, physical


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    import sys
    root = Path(sys.argv[1])
    dest = Path(sys.argv[2]) if len(sys.argv)>2 else Path(__file__).resolve().parents[1]/"inputs"
    dest.mkdir(exist_ok=True, parents=True)
    folder=root/"lorenz96_standard"
    scale=np.asarray(json.loads((folder/"JODE/config.json").read_text())["scaling"]["range"])
    factor=scale[None,:]/scale[:,None]
    first,jac,_=load_model(folder/"JODE/predictions.npz")
    paths=path_matrices(jac)
    bases=local_decay_bases(paths[:,0]*factor)
    refs=propagate(paths,32)
    rows=[]
    for m in MODELS:
        run=folder/("SPIN-Stage1" if m=="SPIN" else m)
        states,j,pred=load_model(run/"predictions.npz")
        np.testing.assert_array_equal(states,first)
        np.testing.assert_allclose(j,jac)
        vals,details,control=assess(m,propagate(path_matrices(pred),32),refs,bases,factor,32)
        verify_published(m,control,root/"green_key_horizons.csv")
        rows.extend(vals)
        print(m,"verified. Complex pairs",[(k,sum(b.shape[1]==2 for _,b in v)) for k,v in bases.items()])
    write(dest/"lorenz_modes.csv",rows)

if __name__=="__main__":
    main()
