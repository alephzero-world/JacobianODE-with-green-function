"""One optimizer/data order/stopping policy across native Torch and real SciML gradients."""
import csv
import time
import numpy as np
import torch
from .common import write


def predict_windows(backend,batches,require_finite=True):
    result=np.concatenate([backend.predict(batches[i:i+backend.cfg['batch_size']])
        for i in range(0,len(batches),backend.cfg['batch_size'])])
    if require_finite and not np.isfinite(result).all():raise FloatingPointError('Nonfinite prediction')
    return result


def validation_mse(backend,batch):
    prediction=predict_windows(backend,batch);w=backend.cfg['warmup']
    return float(np.mean((prediction[:,w:]-batch[:,w:])**2))


def train(backend,batches,seed,folder):
    from experiments.exp03_convergence.run import PlateauMonitor
    cfg=backend.cfg;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'best.pt').exists():raise FileExistsError('Refusing to overwrite training')
    # Trigger compilation without an optimizer update; formal initialization is unchanged.
    warm_start=time.perf_counter();backend.theta.grad=None;torch.manual_seed(seed)
    backend.loss(batches['train'][:1],backward=True);backend.theta.grad=None
    warm_seconds=time.perf_counter()-warm_start;torch.manual_seed(seed);np.random.seed(seed)
    optimizer=torch.optim.AdamW([backend.theta],lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    monitor=PlateauMonitor(cfg['plateau_patience'],cfg['plateau_min_relative_improvement'])
    rng=np.random.default_rng(seed);best=float('inf');best_step=None;step=0;history=[]
    initial=validation_mse(backend,batches['val']);started=time.perf_counter()
    stop_reason='max_optimizer_steps';sums=np.zeros(3);seen=0;finished=False
    while step<cfg['max_optimizer_steps'] and not finished:
        order=rng.permutation(len(batches['train']))
        for offset in range(0,len(order),cfg['batch_size']):
            batch=batches['train'][order[offset:offset+cfg['batch_size']]]
            backend.training_alpha=max(0.,1-step/720) if cfg['arm']=='jacobianode' else 0.
            optimizer.zero_grad(set_to_none=True);part=backend.loss(batch,backward=True)
            if not np.isfinite(part['loss']) or backend.theta.grad is None or not torch.isfinite(backend.theta.grad).all():
                raise FloatingPointError('Nonfinite loss/gradient')
            norm=float(torch.nn.utils.clip_grad_norm_([backend.theta],cfg['gradient_clip_norm'],error_if_nonfinite=True))
            optimizer.step();step+=1;sums+=len(batch)*np.array([part['loss'],part['raw_mse'],part['loop']]);seen+=len(batch)
            if step%cfg['validation_every_steps'] and step!=cfg['max_optimizer_steps']:continue
            val=validation_mse(backend,batches['val'])
            if not np.isfinite(val):raise FloatingPointError('Nonfinite validation score')
            if val<best:
                best=val;best_step=step
                torch.save(dict(theta=backend.theta.detach().clone(),config=cfg,seed=seed,step=step,val_mse=val),folder/'best.pt')
            plateau=monitor.observe(val) if step>=cfg['min_optimizer_steps'] else False
            means=sums/seen
            row=dict(optimizer_step=step,train_loss=float(means[0]),train_raw_mse=float(means[1]),train_loop_mse=float(means[2]),
                val_raw_mse=val,best_val_mse=best,best_optimizer_step=best_step,gradient_norm=norm,
                teacher_forcing=backend.training_alpha,patience_count=monitor.bad_checks,
                patience_active=step>=cfg['min_optimizer_steps'],elapsed_seconds=time.perf_counter()-started)
            history.append(row)
            with (folder/'history.csv').open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(row));writer.writeheader();writer.writerows(history)
            torch.save(dict(theta=backend.theta.detach().clone(),optimizer=optimizer.state_dict(),config=cfg,seed=seed,
                step=step,val_mse=val,role='last state; incomplete runs restart fresh'),folder/'last.pt')
            if len(history)==1 or len(history)%10==0 or plateau or step==cfg['max_optimizer_steps']:
                patience=f"{monitor.bad_checks}/{cfg['plateau_patience']}" if step>=cfg['min_optimizer_steps'] else 'inactive'
                print(f"{cfg['arm']} seed={seed} update={step}/{cfg['max_optimizer_steps']} val_raw={val:.8g} patience={patience}",flush=True)
            if plateau:stop_reason='validation_plateau'
            finished=plateau or step>=cfg['max_optimizer_steps'];sums[:]=0;seen=0
            if finished:break
    saved=torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
    with torch.no_grad():backend.theta.copy_(saved['theta'])
    return dict(arm=cfg['arm'],model_seed=seed,parameters=backend.theta.numel(),optimizer_steps=step,
        best_optimizer_step=best_step,best_val_free_mse=best,initial_val_mse=initial,stop_reason=stop_reason,
        training_elapsed_seconds=time.perf_counter()-started,compilation_warmup_seconds=warm_seconds,
        batch_order='NumPy PCG64(seed) epoch permutations; same sequence for every arm',
        dtype='float64',teacher_forcing_policy='720-update decay' if cfg['arm']=='jacobianode' else 'none',
        experiment_identity=cfg['experiment_identity'])
