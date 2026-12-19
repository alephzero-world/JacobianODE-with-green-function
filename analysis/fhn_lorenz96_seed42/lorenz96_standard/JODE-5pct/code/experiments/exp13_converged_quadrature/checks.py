"""Train/validation-only numerical refinement and complete-loss directional checks."""
import numpy as np
import torch
import random


def gradient_check(backend,batch):
    cfg=backend.cfg;seed=9042
    original=backend.theta.detach().clone();rng=torch.get_rng_state().clone()
    numpy_rng=np.random.get_state();python_rng=random.getstate()
    def reset_sampling():
        torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    direction=np.random.default_rng(seed).normal(size=len(original));direction/=np.linalg.norm(direction)
    backend.theta.grad=None;reset_sampling()
    initial=backend.loss(batch,backward=True)
    grad=backend.theta.grad.detach().numpy().copy()
    automatic=float(grad@direction);rows=[]
    try:
        for step in (1e-4,1e-5,1e-6):
            results=[]
            for sign in (1,-1):
                with torch.no_grad():backend.theta.copy_(original+sign*step*torch.tensor(direction))
                reset_sampling();results.append(backend.loss(batch,backward=False)['loss'])
            fd=(results[0]-results[1])/(2*step)
            difference=abs(fd-automatic);threshold=1e-6+1e-3*max(abs(fd),abs(automatic))
            rows.append(dict(step=step,finite_difference=fd,automatic=automatic,abs_difference=difference,
                allowed_difference=threshold,passed=bool(np.isfinite(fd) and difference<=threshold)))
    finally:
        with torch.no_grad():backend.theta.copy_(original)
        backend.theta.grad=None;torch.set_rng_state(rng);np.random.set_state(numpy_rng);random.setstate(python_rng)
    passed=any(rows[i]['passed'] and rows[i+1]['passed'] for i in range(2))
    return dict(passed=passed,rows=rows,initial_loss=initial,
        finite_gradients=bool(np.isfinite(grad).all()),gradient_norm=float(np.linalg.norm(grad)))


def prediction_checks(backend,data,batches):
    scale=np.asarray(backend.cfg['scaling']['state_range']);w=backend.cfg['warmup'];rows=[]
    for split in ('train','val'):
        values=data[split]
        long=np.zeros((len(values),w+100,2));long[:,:w]=values[:,:w]
        for horizon,batch in (('short',batches[split]),('long',long)):
            predictions=[];refined=[];path_refined=[]
            for start in range(0,len(batch),backend.cfg['batch_size']):
                part=batch[start:start+backend.cfg['batch_size']]
                predictions.append(backend.predict(part));refined.append(backend.predict(part,refine=True))
                if backend.arm=='jacobianode':
                    old=backend.cfg
                    try:
                        backend.cfg={**old,'anchor_gauss_points':old['anchor_gauss_points']*2,'line_gauss_points':old['line_gauss_points']*2}
                        path_refined.append(backend.predict(part))
                    finally:backend.cfg=old
            ordinary=np.concatenate(predictions);fine=np.concatenate(refined)
            per_case=np.sqrt(np.mean(((ordinary[:,w:]-fine[:,w:])/scale)**2,axis=1))
            maximum=float(np.max(per_case));finite=bool(np.isfinite(ordinary).all() and np.isfinite(fine).all())
            row=dict(split=split,horizon=horizon,finite=finite,worst_coordinate_nrmse=maximum if np.isfinite(maximum) else None,
                integration_passed=bool(finite and maximum<=1e-3))
            if path_refined:
                change=float(np.max(np.sqrt(np.mean(((ordinary[:,w:]-np.concatenate(path_refined)[:,w:])/scale)**2,axis=1))))
                row.update(path_quadrature_nrmse=change if np.isfinite(change) else None,path_passed=bool(np.isfinite(change) and change<=1e-3))
            row['passed']=row['integration_passed'] and row.get('path_passed',True);rows.append(row)
    return dict(passed=all(row['passed'] for row in rows),rows=rows,test_used=False)
