"""Compare the saved 12D Lorenz-96 fits with published JODE metrics.

The literature values are transcribed from Eisen et al., arXiv:2507.01946v2,
Table 1 and Tables S1/S2 (the 12D companion to Figure 4, Figure S2C).
The additional 5% run is evaluated on clean forecast histories; published evaluation conventions may differ.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BENCHMARK = HERE.parents[2] / 'analysis/fhn_lorenz96_seed42/lorenz96_standard'


def compare():
    # Each tuple lists the original mean and SD across five initializations.
    published = [(1, .0035, .0007, .012, .003, 1.2, .2),
                 (5, .014, .001, .053, .006, 2.7, .2),
                 (10, .038, .002, .153, .008, 4.6, .1)]
    for noise, mse, mse_sd, jmse, jmse_sd, frob, frob_sd in published:
        yield dict(study='Eisen et al., 2025', model='JacobianODE', noise_percent=noise, fits=5,
                   parameters=6857000, forecast_mse=mse, forecast_mse_sd=mse_sd,
                   jacobian_entry_mse=jmse, jacobian_entry_mse_sd=jmse_sd,
                   jacobian_mean_frobenius=frob, jacobian_mean_frobenius_sd=frob_sd)
    for model in ('JODE', 'sJODE', 'gJODE', 'TS-JODE', 'SPIN-Stage1'):
        folder = BENCHMARK / model
        config = json.loads((folder / 'config.json').read_text())
        with np.load(folder / 'predictions.npz', allow_pickle=False) as a:
            e_state = a['windows_pred'][:, 15:, :] - a['windows_true'][:, 15:, :]
            e_jac = a['jacobian_pred'] - a['jacobian_true']
        if e_state.shape != (384, 10, 12) or e_jac.shape != (9600, 12, 12):
            raise ValueError(f'Unexpected test layout: {model}')
        yield dict(study='This study', model=model, noise_percent=config['noise_percent'], fits=1,
                   parameters=config['parameters'], forecast_mse=float(np.mean(e_state**2)), forecast_mse_sd='',
                   jacobian_entry_mse=float(np.mean(e_jac**2)), jacobian_entry_mse_sd='',
                   jacobian_mean_frobenius=float(np.mean(np.linalg.norm(e_jac, axis=(-2,-1)))),
                   jacobian_mean_frobenius_sd='')


    folder = BENCHMARK / 'JODE-5pct' / 'results'
    config = json.loads((folder / 'config.json').read_text())
    with np.load(folder / 'predictions.npz', allow_pickle=False) as a:
        e_state = a['windows_pred_clean_input'][:, 15:, :] - a['windows_true'][:, 15:, :]
        e_jac = a['jacobian_pred'] - a['jacobian_true']
    if e_state.shape != (384, 10, 12) or e_jac.shape != (9600, 12, 12):
        raise ValueError('Unexpected 5% test layout')
    yield dict(study='This study', model='JODE', noise_percent=config['noise_percent'], fits=1,
               parameters=config['parameters'], forecast_mse=float(np.mean(e_state**2)), forecast_mse_sd='',
               jacobian_entry_mse=float(np.mean(e_jac**2)), jacobian_entry_mse_sd='',
               jacobian_mean_frobenius=float(np.mean(np.linalg.norm(e_jac, axis=(-2,-1)))),
               jacobian_mean_frobenius_sd='')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    rows = list(compare())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
