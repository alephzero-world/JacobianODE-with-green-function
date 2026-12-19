"""Read-only convergence checks on frozen trained checkpoints that failed V13."""
import numpy as np
import torch
from .common import ROOT,read,write,digest,config,arm_config,load_trainval,stamp
from .backends import Backend
from .checks import prediction_checks,gradient_check


def check(cfg=None,output=None):
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
    cfg=config(require_ready=False) if cfg is None else cfg.copy()
    if cfg['rk4_substeps'] is None:cfg.update(rk4_substeps=8,julia_tolerance=1e-5)
    data,batches=load_trainval();manifest=read(ROOT/'references/manifest.json');rows=[]
    for seed in sorted(int(seed) for seed in manifest):
        folder=ROOT/'references'/f'seed-{seed}';record=manifest[str(seed)]
        for name,h in record['files_sha256'].items():
            if digest(folder/name)!=h:raise ValueError('Frozen reference changed')
        before=digest(folder/'best.pt');saved=torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
        backend=Backend(arm_config(cfg,'jacobianode'),seed)
        with torch.no_grad():backend.theta.copy_(saved['theta'])
        gradient=gradient_check(backend,batches['train'][:2]);numerical=prediction_checks(backend,data,batches)
        assert digest(folder/'best.pt')==before
        row=dict(seed=seed,source_checkpoint_sha256=before,best_optimizer_step=saved['step'],
            passed=bool(gradient['passed'] and numerical['passed']),gradient=gradient,numerical=numerical)
        rows.append(row)
        print(f'Frozen V13 seed {seed} convergence: {row["passed"]}',flush=True)
    result=dict(passed=all(r['passed'] for r in rows),rows=rows,optimizer_updates=0,test_evaluated=False,
        weights_reused_for_training=False,anchor_gauss_points=16,line_gauss_points=24)
    if output is not None:write(output,result)
    return result


if __name__=='__main__':
    result=check(output=ROOT/'preparation'/('frozen-regression-'+stamp()+'.json'))
    if not result['passed']:raise SystemExit('Frozen trained checkpoints did not pass convergence')
