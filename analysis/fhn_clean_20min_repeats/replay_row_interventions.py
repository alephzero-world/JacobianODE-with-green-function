"""Replay the final manuscript's FHN row interventions from archived weights.

This is a reconstruction from the final Methods and existing numerical kernels.
It uses the original fixed and phase-balanced starts and never trains a model.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import expit

ROOT = Path(__file__).resolve().parent
BENCH = ROOT.parent / 'fhn_lorenz96_seed42'
SUPPLEMENT = ROOT.parents[1] / 'reproducibility' / 'synthetic'
sys.path.insert(0, str(SUPPLEMENT / 'scripts'))
from fhn_modes import augmented_rhs, expm2, network, true_jacobian


def repeat_network(folder, config):
    with np.load(folder / 'selected_params.npz', allow_pickle=False) as params:
        theta = params['theta']
    layers = []
    offset = 0
    widths = [2, *config['widths'], 4]
    for ni, no in zip(widths[:-1], widths[1:], strict=True):
        end = offset + ni * no
        layers.append((theta[offset:end].reshape(ni, no), theta[end:end + no]))
        offset = end + no
    if offset != len(theta):
        raise ValueError('Unexpected parameter layout')
    scale = np.asarray(config['scaling']['range']) if config['jacobian_scaling'] == 'output_only' else np.ones(2)

    def predict(states):
        chunks = []
        for x in np.array_split(states, max(1, (len(states) + 1023) // 1024)):
            for w, b in layers[:-1]:
                x = x @ w + b
                x *= expit(x)
            w, b = layers[-1]
            chunks.append((x @ w + b).reshape(-1, 2, 2) * scale[:, None])
        return np.concatenate(chunks)

    return predict


def reference(starts, dt, horizon):
    initial = np.column_stack([starts, np.tile(np.eye(2).ravel(), (len(starts), 1))]).ravel()
    sol = solve_ivp(lambda t, y: augmented_rhs(y.reshape(-1, 6)).ravel(),
                    (0, horizon * dt), initial, method='DOP853',
                    rtol=2e-11, atol=2e-13, max_step=dt / 4, dense_output=True)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol


def propagation(predict, solution, count, dt, substeps, horizons):
    """Apply the same fourth-order Magnus updates to three row choices."""
    h = dt / substeps
    phi = np.broadcast_to(np.eye(2), (3, count, 2, 2)).copy()
    endpoints = {}
    # Process one observation interval at a time, evaluating the network once
    # for all three interventions. This bounds memory for the 192-origin cohort.
    for step in range(max(horizons)):
        nodes = (step * substeps + np.arange(substeps)[:, None] + .5
                 + np.array([-1., 1.]) * np.sqrt(3) / 6) * h
        states = solution.sol(nodes.ravel()).T.reshape(-1, count, 6)[..., :2]
        shape = (substeps, 2, count, 2, 2)
        estimated = predict(states.reshape(-1, 2)).reshape(shape)
        analytic = true_jacobian(states).reshape(shape)
        mats = np.stack([estimated, estimated.copy(), estimated.copy()])
        mats[1, ..., 0, :] = analytic[..., 0, :]
        mats[2, ..., 1, :] = analytic[..., 1, :]
        early, late = mats[:, :, 0], mats[:, :, 1]
        generators = h * (early + late) / 2 + np.sqrt(3) * h*h * (late @ early - early @ late) / 12
        factors = expm2(generators.reshape(-1, 2, 2)).reshape(generators.shape)
        for j in range(substeps):
            phi = factors[:, j] @ phi
        if step + 1 in horizons:
            endpoints[step + 1] = phi.copy()
    return endpoints


def score(predicted, truth, scale):
    denom = np.linalg.norm(truth * scale)
    if denom == 0:
        raise ValueError('Reference response vanished')
    return 100 * np.linalg.norm((predicted - truth) * scale) / denom


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--study', choices=['repeats', 'primary'], default='repeats')
    parser.add_argument('--cohort', choices=['fixed', 'balanced'], default='fixed')
    parser.add_argument('--horizons', nargs='+', type=int, default=[5, 10])
    parser.add_argument('--substeps', nargs='+', type=int, default=[32, 64])
    args = parser.parse_args()
    if min(args.horizons) < 1 or min(args.substeps) < 1:
        parser.error('Positive horizons and subdivisions are required')
    if args.cohort == 'balanced' and max(args.horizons) > 10:
        parser.error('The phase-balanced replay is restricted to steps 1–10')
    if args.output.exists():
        parser.error('Choose a new output file')

    with np.load(BENCH / 'fhn_noise00/data/fhn_noise_00.npz') as data:
        test = data['clean_values'][data['test_ids']]
        scale = np.ptp(data['clean_values'][data['train_ids']], axis=(0, 1))
        dt = float(data['times'][1] - data['times'][0])
    if args.cohort == 'fixed':
        starts = test[:, [100, 500, 900], :].reshape(-1, 2)
    else:
        with np.load(SUPPLEMENT / 'inputs/phase_starts.npz') as phases:
            starts = phases['states'][:192]
    sol = reference(starts, dt, max(args.horizons))
    truth = {k: sol.sol(k * dt).reshape(len(starts), 6)[:, 2:].reshape(-1, 2, 2) for k in args.horizons}
    coordinate_scales = {'physical': np.ones((2, 2)), 'range': scale[None, :] / scale[:, None]}

    runs = []
    if args.study == 'repeats':
        with (ROOT / 'checkpoint_selection.csv').open(newline='', encoding='utf-8') as f:
            for row in csv.DictReader(f):
                weights = ROOT / row['archive_path']
                if hashlib.sha256(weights.read_bytes()).hexdigest() != row['checkpoint_sha256']:
                    raise ValueError(f'Checkpoint hash mismatch: {weights}')
                config = json.loads((weights.parent / 'config.json').read_text())
                runs.append((row['model'], int(row['seed']), 0, repeat_network(weights.parent, config)))
        test_j = test[:, 14:, :].reshape(-1, 2)
    else:
        for noise in (0, 5):
            for name in ('JODE', 'sJODE', 'gJODE', 'TS-JODE'):
                runs.append((name, 42, noise, network(BENCH / f'fhn_noise{noise:02d}' / name)))
        test_j = test.reshape(-1, 2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = ['study', 'model', 'seed', 'noise_percent', 'cohort', 'substeps', 'step', 'coordinates',
              'row_share_y_percent', 'original_error_percent', 'correct_x_error_percent', 'correct_y_error_percent',
              'sensitivity_x_percent', 'sensitivity_y_percent']
    with args.output.open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        actual_j = true_jacobian(test_j)
        for name, seed, noise, predict in runs:
            errors = (predict(test_j) - actual_j)**2
            share = 100 * errors[:, 1, :].sum() / errors.sum()
            for n in args.substeps:
                pred = propagation(predict, sol, len(starts), dt, n, args.horizons)
                for k, (original, correct_x, correct_y) in pred.items():
                    for coords, scaling in coordinate_scales.items():
                        b = truth[k]
                        denom = np.linalg.norm(b * scaling)
                        writer.writerow(dict(study=args.study, model=name, seed=seed, noise_percent=noise,
                            cohort=args.cohort, substeps=n, step=k, coordinates=coords, row_share_y_percent=share,
                            original_error_percent=score(original,b,scaling), correct_x_error_percent=score(correct_x,b,scaling),
                            correct_y_error_percent=score(correct_y,b,scaling),
                            sensitivity_x_percent=100*np.linalg.norm((correct_x-original)*scaling)/denom,
                            sensitivity_y_percent=100*np.linalg.norm((correct_y-original)*scaling)/denom))
                f.flush()
                print(name, seed, noise, n, 'completed', flush=True)


if __name__ == '__main__':
    main()
