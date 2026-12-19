"""Reconstruct the final sleep-state diagnostics from saved ECoG arrays.

This implements the revised manuscript's formulas with the existing Green
integration code. The collaborators' full prediction/dynamics archives are
required for the action, direction and multihorizon calculations. With the
public interval summary alone, the script repeats the 200-ms omissions.
"""
import argparse
import csv
import itertools
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / 'ecog' / 'code'))
from experiments.exp_ecog_green.analysis import integrate_transition, response_metrics, select_start_indices
from experiments.exp_ecog_green.run import load_continuous_jacobian

HORIZONS = (5, 10, 30, 50)
LAGS = (1, 2, 4)


def write_csv(path, rows):
    with path.open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def local_action(states, jacobians, ranges, dt):
    """Central differences on 119 common starts in each 125-point window."""
    if states.shape != (8, 125, 16) or jacobians.shape != (8, 125, 16, 16):
        raise ValueError('Expected eight 125-sample windows, 16 channels')
    if np.any(ranges <= 0) or not np.isfinite(states).all() or not np.isfinite(jacobians).all():
        raise ValueError('Invalid states, ranges, or Jacobians')
    velocity = (states[:, 2:] - states[:, :-2]) / (2 * dt)
    dx = np.diff(states, axis=1)
    full = np.einsum('btij,btj->bti', jacobians[:, :-1], dx)
    diag = np.diagonal(jacobians[:, :-1], axis1=-2, axis2=-1) * dx
    for lag in LAGS:
        # t=1,...,119. Endpoints at t+lag must admit a central difference.
        change = velocity[:, lag:lag + 119] - velocity[:, :119]
        a_diag = sum(diag[:, 1+k:120+k] for k in range(lag))
        a_full = sum(full[:, 1+k:120+k] for k in range(lag))
        for name, weight in [('raw', np.ones_like(ranges)), ('range', dt / ranges)]:
            mse0 = np.mean((change * weight)**2)
            if mse0 <= 0:
                raise ValueError('Zero-action reference has zero MSE')
            md = np.mean(((change - a_diag) * weight)**2)
            mf = np.mean(((change - a_full) * weight)**2)
            yield dict(lag_ms=round(1000*lag*dt), units=name, pairs=8*119,
                       zero_mse=mse0, diagonal_mse=md, full_mse=mf,
                       diagonal_gain_percent=100*(1-md/mse0), full_gain_percent=100*(1-mf/mse0),
                       full_vs_diag_pp=100*(md-mf)/mse0)


def sampled_directions(states, ranges):
    ranks, projection = [], []
    for increments in np.diff(states, axis=1) / ranges:
        _, singular, vh = np.linalg.svd(increments, full_matrices=False)
        energy = singular**2
        if energy.sum() == 0:
            raise ValueError('A recording window has zero increment energy')
        rank = int(np.searchsorted(np.cumsum(energy), .9*energy.sum()) + 1)
        ranks.append(rank)
        projection.append(np.sum(vh[:rank]**2, axis=0))
    return ranks, np.median(projection, axis=0)


def green_summaries(jacobian, dt):
    starts, longest = select_start_indices(len(jacobian), dt, .2, .1, .05)
    if len(starts) != 38 or longest != 50:
        raise ValueError('Expected 38 matched starts at 4-ms steps')
    phi = [integrate_transition(jacobian, dt, int(start), longest) for start in starts]
    for h in HORIZONS:
        metrics = [response_metrics(p[:h+1], dt) for p in phi]
        yield dict(horizon_ms=round(h*dt*1000),
                   spread=float(np.median([r['spread'] for r in metrics])),
                   n_eff=float(np.nanmedian([r['n_eff'] for r in metrics])))


def omission_ratios(rows):
    for model, horizon in sorted({(r['model'], int(r['horizon_ms'])) for r in rows}):
        group = [r for r in rows if r['model'] == model and int(r['horizon_ms']) == horizon]
        nrem = [r for r in group if r['stage'] == 'NREM']
        rem = [r for r in group if r['stage'] == 'REM']
        if len(nrem) != 4 or len(rem) != 4 or len({r['interval'] for r in group}) != 8:
            raise ValueError(f'{model}, {horizon}: expected four distinct intervals per state')
        for i, j in itertools.product([None, *range(4)], repeat=2):
            n = [r for k, r in enumerate(nrem) if k != i]
            r = [r for k, r in enumerate(rem) if k != j]
            result = dict(model=model, horizon_ms=horizon,
                          omitted_nrem='' if i is None else nrem[i]['interval'],
                          omitted_rem='' if j is None else rem[j]['interval'])
            for metric in ('spread', 'n_eff'):
                result[metric+'_ratio'] = np.median([float(x[metric]) for x in n]) / np.median([float(x[metric]) for x in r])
            yield result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--manifest', type=Path, help='CSV: model,stage,interval,arm_root')
    group.add_argument('--interval-summary', type=Path, help='Existing 200-ms summary CSV for public replay')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    green, action, directions = [], [], []
    if args.interval_summary:
        with args.interval_summary.open(newline='', encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                green.append(dict(model=row['method'], stage=row['stage'], interval=row['interval'],
                                  horizon_ms=200, spread=row['spread'], n_eff=row['n_eff']))
    else:
        with args.manifest.open(newline='', encoding='utf-8-sig') as f:
            records = list(csv.DictReader(f))
        for row in records:
            root = (args.manifest.parent / row['arm_root']).resolve()
            meta = {k:row[k] for k in ('model','stage','interval')}
            with np.load(root/'predictions.npz', allow_pickle=False) as prediction, np.load(root/'dynamics.npz', allow_pickle=False) as dynamics:
                states = prediction['test_true']
                jacobian = dynamics['test_physical_J']
                ranges = dynamics['training_channel_range']
                channels = dynamics['channels']
            continuous, saved_channels, dt, *_ = load_continuous_jacobian(root, 'test')
            if not np.isclose(dt, .004) or not np.array_equal(channels, saved_channels):
                raise ValueError(f'Unexpected sampling or channels: {root}')
            action.extend({**meta, **result} for result in local_action(states, jacobian, ranges, dt))
            ranks, projections = sampled_directions(states, ranges)
            directions.extend({**meta, 'channel':ch, 'rank_min':min(ranks), 'rank_max':max(ranks), 'projection':v}
                              for ch, v in zip(channels, projections, strict=True))
            green.extend({**meta, **result} for result in green_summaries(continuous, dt))
        write_csv(args.output/'action.csv', action)
        write_csv(args.output/'sampled_directions.csv', directions)
    write_csv(args.output/'green_interval_metrics.csv', green)
    write_csv(args.output/'green_omissions.csv', list(omission_ratios(green)))


if __name__ == '__main__':
    main()
