"""Check Lorenz–96 response rankings against direct analytic RK4 propagation."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
BENCH = REPO / 'analysis/fhn_lorenz96_seed42'
sys.path.insert(0, str(BENCH))
sys.path.insert(0, str(REPO / 'reproducibility/synthetic/scripts'))
from verify import reference_jacobian
from lorenz_modes import propagate
from lorenz96_multiscale.analyze_green_all_steps import integrate

LEADS = (5, 10, 100, 200)
MODELS = ('JODE', 'sJODE', 'gJODE', 'SPIN-Stage1', 'TS-JODE')


def direct(starts, manifest, subdivisions):
    dt = manifest['dt'] / subdivisions
    rates = np.asarray(manifest.get('rate', np.ones(12)))
    def rhs(z, phi):
        f = rates * ((np.roll(z, -1, axis=-1)-np.roll(z, 2, axis=-1))*np.roll(z, 1, axis=-1)-z+manifest['forcing'])
        return f, reference_jacobian(z, manifest) @ phi
    z = starts.copy()
    phi = np.broadcast_to(np.eye(12), (len(z),12,12)).copy()
    results = {}
    for step in range(1, 201):
        for _ in range(subdivisions):
            a, A = rhs(z, phi)
            b, B = rhs(z+dt*a/2, phi+dt*A/2)
            c, C = rhs(z+dt*b/2, phi+dt*B/2)
            d, D = rhs(z+dt*c, phi+dt*C)
            z += dt*(a+2*b+2*c+d)/6
            phi += dt*(A+2*B+2*C+D)/6
        if step in LEADS:
            results[step] = phi.copy()
    return results


def analyze(folder, name, multiscale):
    manifest = json.loads((folder/'data/manifest.json').read_text())
    with np.load(folder/'data'/manifest['data_file']) as data:
        clean = data['clean_values'] if 'clean_values' in data else data['values']
        test = clean[data['test_ids']]
        scale = np.ptp(clean[data['train_ids']], axis=(0,1))
    origins = (0,10662,21324) if multiscale else (100,500,900)
    starts = test[:,origins,:].reshape(-1,12)
    paths = np.stack([test[i,k:k+201] for i in range(8) for k in origins])
    true_paths = reference_jacobian(paths, manifest)

    def archived(j):
        if multiscale:
            p = integrate(j, manifest['dt'])
            return {k:p[:,k-1] for k in LEADS}
        p = propagate(j,32)
        return {k:p[k][0] for k in LEADS}

    weight = scale[None,:]/scale[:,None] if multiscale else 1.
    def error(a,b):
        delta = (a-b)*weight
        ref = b*weight
        if multiscale:
            return 100*np.mean(np.linalg.norm(delta,axis=(-2,-1))/np.linalg.norm(ref,axis=(-2,-1)))
        return 100*np.linalg.norm(delta)/np.linalg.norm(ref)

    old = archived(true_paths)
    truth16, truth32 = direct(starts, manifest, 16), direct(starts, manifest, 32)
    for h in LEADS:
        yield dict(benchmark=name, model='reference', step=h,
                   archived_error_percent='', direct_error_percent=error(old[h],truth32[h]),
                   reference_refinement_percent=error(truth16[h],truth32[h]))
    for model in MODELS:
        with np.load(folder/model/'predictions.npz',allow_pickle=False) as pred:
            if multiscale:
                j = pred['green_path_jacobian_pred']
            else:
                matrices = pred['jacobian_pred'].reshape(8,1200,12,12)
                j = np.stack([matrices[i,k:k+201] for i in range(8) for k in origins])
        estimates = archived(j)
        for h in LEADS:
            yield dict(benchmark=name,model=model,step=h,archived_error_percent=error(estimates[h],old[h]),
                       direct_error_percent=error(estimates[h],truth32[h]),reference_refinement_percent='')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    a = p.parse_args()
    rows = list(analyze(BENCH/'lorenz96_standard','L96-U',False))
    rows.extend(analyze(BENCH/'lorenz96_multiscale','L96-M',True))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x',newline='',encoding='utf-8') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


if __name__ == '__main__':
    main()
