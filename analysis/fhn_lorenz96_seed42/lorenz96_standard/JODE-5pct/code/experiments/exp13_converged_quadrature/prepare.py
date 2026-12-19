"""Numerical controls, genuine SciML adjoints and two updates per method; no test evaluation."""
import time
import numpy as np
import torch
from .common import ROOT,ARMS,SEEDS,config,arm_config,load_trainval,write,digest,identity,stamp
from .backends import Backend,JuliaWorker
from .checks import gradient_check,prediction_checks


def controls(worker,cfg,data,batches):
    from experiments.exp09_stable_consistency.preflight import integrate_truth,score
    scale=np.asarray(cfg['scaling']['state_range']);cases=[]
    for split in ('train','val'):
        cases.extend([(split,'short',batches[split][:,14:]),(split,'long',data[split][:,14:115])])
    rk=[];native=[]
    for substeps in (8,16,32):
        checks=[]
        for split,horizon,truth in cases:
            result=integrate_truth(truth[:,0],cfg['dt'],truth.shape[1]-1,substeps,cfg['epsilon'],cfg['a'],np.float64)
            checks.append(dict(split=split,horizon=horizon,**score(result[:,1:],truth[:,1:],scale,1e-3)))
        rk.append(dict(substeps=substeps,passed=all(c['passed'] for c in checks),checks=checks))
        print(f"V13 true-FHN RK4 x{substeps}: {rk[-1]['passed']}",flush=True)
    for tolerance in (1e-5,1e-6,1e-7):
        checks=[]
        for split,horizon,truth in cases:
            result=worker.call('truth',initial=truth[:,0].tolist(),steps=truth.shape[1]-1,dt=cfg['dt'],
                epsilon=cfg['epsilon'],a=cfg['a'],tolerance=tolerance)
            checks.append(dict(split=split,horizon=horizon,**score(np.asarray(result['prediction']),truth[:,1:],scale,1e-3)))
        native.append(dict(tolerance=tolerance,passed=all(c['passed'] for c in checks),checks=checks))
        print(f"V13 true-FHN SciML tol={tolerance}: {native[-1]['passed']}",flush=True)
    accepted=[r['substeps'] for r in rk if r['passed']]
    tolerances=[r['tolerance'] for r in native if r['passed']]
    if not accepted or not tolerances:raise AssertionError('No solver candidate passes train/validation controls')
    return dict(rk4=rk,sciml=native,rk4_substeps=accepted[0],tolerance_candidates=tolerances,
        reference='frozen float64 Radau-generated FHN observations',test_used=False)


def prepare(output=None):
    from .learning import train
    torch.set_num_threads(1);torch.set_default_dtype(torch.float64)
    cfg=config(require_ready=False);output=ROOT/'preparation'/('trainval-'+stamp()) if output is None else output
    output.mkdir(parents=True,exist_ok=False)
    write(ROOT/'PREPARATION_VERIFICATION.json',dict(status='preparing',experiment_identity=cfg['experiment_identity']))
    started=time.perf_counter();evidence=dict(status='preparing',test_evaluated=False,final_training_completed=False,
        experiment_identity=cfg['experiment_identity'],scope='train/validation only, actual backend gradients',checks=[])
    try:
        data,batches=load_trainval()
        with JuliaWorker() as worker:
            evidence['julia']=worker.info;evidence['julia_startup_seconds']=worker.startup_seconds
            chosen=controls(worker,cfg,data,batches);evidence['numerical_controls']=chosen
            cfg['rk4_substeps']=chosen['rk4_substeps'];grad_selection=[];selection=None
            for tol in chosen['tolerance_candidates']:
                cfg['julia_tolerance']=tol;checks={}
                for arm in ARMS:
                    torch.manual_seed(42);backend=Backend(arm_config(cfg,arm),42,worker)
                    checks[arm]=gradient_check(backend,batches['train'][:2])
                grad_selection.append(dict(tolerance=tol,checks=checks))
                if all(row['passed'] and row['finite_gradients'] for row in checks.values()):selection=tol;break
            evidence['gradient_candidate_selection']=grad_selection
            if selection is None:raise AssertionError('Complete-loss directional derivatives failed')
            cfg['julia_tolerance']=selection
            from .regression import check as regression_check
            regression=regression_check(cfg,output/'trained_checkpoint_regression.json')
            evidence['trained_checkpoint_regression']=regression
            if not regression['passed']:raise AssertionError('Previously failed trained checkpoint convergence did not pass')
            for seed in SEEDS:
                for arm in ARMS:
                    torch.manual_seed(seed);np.random.seed(seed);backend=Backend(arm_config(cfg,arm),seed,worker)
                    loss=backend.loss(batches['train'][:2]);finite=bool(torch.isfinite(backend.theta.grad).all())
                    item=dict(arm=arm,seed=seed,parameters=backend.theta.numel(),loss=loss,finite_gradients=finite)
                    if not finite:raise AssertionError(item)
                    if arm=='stiff_neuralode':
                        points=np.array([[-2.,-.5],[.3,.1],[2.,.7]])
                        parity=worker.call('parity',points=points.tolist(),**backend.arguments())
                        with torch.no_grad():raw=backend.model(torch.tensor(points)).numpy()
                        difference=float(np.max(np.abs(raw-np.asarray(parity['raw']))))
                        physical=raw*np.asarray(cfg['scaling']['state_range'])/cfg['stiff_time_scale']
                        full_difference=float(np.max(np.abs(physical-np.asarray(parity['field']))))
                        _,jacobian=backend.field_and_jacobian(points)
                        mirrored=torch.func.vmap(torch.func.jacrev(backend.model))(torch.tensor(points)).detach().numpy()
                        mirrored*=np.asarray(cfg['scaling']['state_range'])[None,:,None]/cfg['stiff_time_scale']
                        jacobian_difference=float(np.max(np.abs(mirrored-jacobian)))
                        if max(difference,full_difference,jacobian_difference)>1e-11:raise AssertionError('Python/Julia physical f/J mismatch')
                        item.update(raw_parity_max_abs=difference,physical_parity_max_abs=full_difference,physical_jacobian_parity_max_abs=jacobian_difference)
                    evidence['checks'].append(item)
                    print(f'V13 seed {seed} {arm} forward/backward PASS',flush=True)
            evidence['smoke_runs']=[]
            for arm in ARMS:
                torch.manual_seed(42);np.random.seed(42);acfg=arm_config(cfg,arm)
                acfg.update(min_optimizer_steps=2,max_optimizer_steps=2,validation_every_steps=1)
                backend=Backend(acfg,42,worker);folder=output/arm
                subset={'train':batches['train'][:16],'val':batches['val'][:4]}
                initial_numerical=prediction_checks(backend,data,batches)
                write(folder/'initial_prediction_checks.json',initial_numerical)
                if not initial_numerical['passed']:raise AssertionError('Initial numerical refinement gate failed: '+arm)
                result=train(backend,subset,42,folder)
                backend.training_alpha=0.
                gradient=gradient_check(backend,batches['train'][:2])
                numerical=prediction_checks(backend,data,batches)
                write(folder/'gradient_check.json',gradient);write(folder/'prediction_checks.json',numerical)
                if not gradient['passed'] or not numerical['passed']:raise AssertionError('Post-smoke checkpoint gate failed: '+arm)
                evidence['smoke_runs'].append(dict(**result,gradient=gradient,prediction_checks=numerical,
                    final_performance_result=False,weights_reused_for_formal_training=False))
            evidence.update(status='passed',rk4_substeps=cfg['rk4_substeps'],julia_tolerance=cfg['julia_tolerance'],
                elapsed_seconds=time.perf_counter()-started,experiment_identity=identity())
            if evidence['experiment_identity']!=cfg['experiment_identity']:raise AssertionError('Code/runtime changed during preparation')
            write(output/'verification.json',evidence);write(output/'config.json',cfg)
            write(ROOT/'PREPARATION_VERIFICATION.json',dict(status='passed',experiment_identity=identity(),
                evidence_directory=output.relative_to(ROOT).as_posix(),evidence_sha256=digest(output/'verification.json'),
                rk4_substeps=cfg['rk4_substeps'],julia_tolerance=cfg['julia_tolerance']))
            print(f'V13 READY: {output}',flush=True)
            return evidence
    except BaseException as exc:
        evidence.update(status='failed',error=type(exc).__name__+': '+str(exc),elapsed_seconds=time.perf_counter()-started)
        write(output/'verification.json',evidence)
        write(ROOT/'PREPARATION_VERIFICATION.json',dict(status='failed',experiment_identity=identity(),
            evidence_directory=output.relative_to(ROOT).as_posix(),error=evidence['error']))
        raise


if __name__=='__main__':prepare()
