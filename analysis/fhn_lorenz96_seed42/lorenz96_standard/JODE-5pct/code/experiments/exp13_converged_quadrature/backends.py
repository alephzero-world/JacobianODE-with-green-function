"""Real SciML adjoints for direct-f models; existing JacobianODE for the J model."""
import json
import os
import subprocess
import time
import numpy as np
import torch
from .common import ROOT,REPO,RUNTIME
from .models import FlatMLP


class JuliaWorker:
    def __init__(self):
        binary=RUNTIME/'julia-1.10.10/bin/julia'
        if not binary.exists() or not (ROOT/'julia/Manifest.toml').exists():
            raise RuntimeError('V13 isolated Julia environment is not installed')
        env=os.environ.copy();env.update(JULIA_DEPOT_PATH=str(RUNTIME/'depot'),JULIA_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        start=time.perf_counter()
        self.process=subprocess.Popen([str(binary),'--startup-file=no','--threads=1','--project='+str(ROOT/'julia'),str(ROOT/'julia/worker.jl')],
            cwd=REPO,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
        self.info=self._read()
        if self.info.get('event')!='ready':raise RuntimeError(self.info)
        self.startup_seconds=time.perf_counter()-start

    def _read(self):
        line=self.process.stdout.readline()
        if not line:raise RuntimeError('Julia worker exited: '+str(self.process.poll()))
        return json.loads(line)

    def call(self,mode,**payload):
        self.process.stdin.write(json.dumps(dict(mode=mode,**payload),allow_nan=False)+'\n');self.process.stdin.flush()
        result=self._read()
        if not result.get('ok'):raise RuntimeError('Julia '+result.get('error','worker failure'))
        return result

    def close(self):
        if self.process.poll() is None:
            try:self.process.stdin.close();self.process.wait(timeout=15)
            except subprocess.TimeoutExpired:self.process.terminate();self.process.wait(timeout=15)

    def __enter__(self):return self
    def __exit__(self,*args):self.close()


class Backend:
    def __init__(self,cfg,seed=42,worker=None):
        self.cfg=cfg;self.arm=cfg['arm'];self.worker=worker
        self.model=FlatMLP(seed,self.arm)
        self.theta=self.model.theta

    def arguments(self,theta=None,tolerance=None):
        return dict(theta=(self.theta.detach().numpy() if theta is None else np.asarray(theta)).tolist(),
            arm=self.arm,dt=self.cfg['dt'],warmup=self.cfg['warmup'],
            scale=self.cfg['scaling']['state_range'],time_scale=self.cfg['stiff_time_scale'],
            tolerance=float(tolerance or self.cfg['julia_tolerance']))

    def loss(self,batch,backward=True):
        if self.arm=='jacobianode':
            from .numerics import predict,loop_loss
            tensor=torch.as_tensor(batch,dtype=torch.float64)
            prediction=predict(self.model,tensor,self.cfg,alpha=getattr(self,'training_alpha',0.))
            trajectory=(prediction[:,self.cfg['warmup']:]-tensor[:,self.cfg['warmup']:]).square().mean()
            loop=loop_loss(self.model,tensor,self.cfg['line_gauss_points'],self.cfg['loop_points'])
            loss=trajectory+self.cfg['loop_weight']*loop
            if backward:loss.backward()
            return dict(loss=float(loss.detach()),raw_mse=float(trajectory.detach()),loop=float(loop.detach()))
        result=self.worker.call('loss_grad' if backward else 'loss',windows=np.asarray(batch).tolist(),**self.arguments())
        if backward:self.theta.grad=torch.tensor(result['gradient'],dtype=torch.float64)
        return dict(loss=result['loss'],raw_mse=result['raw_mse'],loop=0.)

    def predict(self,batch,refine=False):
        batch=np.asarray(batch,dtype=np.float64)
        if self.arm=='jacobianode':
            from .numerics import predict
            cfg={**self.cfg,'rk4_substeps':self.cfg['rk4_substeps']*(2 if refine else 1)}
            with torch.no_grad():return predict(self.model,torch.tensor(batch,dtype=torch.float64),cfg,alpha=0.).numpy()
        result=self.worker.call('predict',prefixes=batch[:,:self.cfg['warmup']].tolist(),
            steps=batch.shape[1]-self.cfg['warmup'],**self.arguments(tolerance=self.cfg['julia_tolerance']/(10 if refine else 1)))
        return np.asarray(result['prediction'],dtype=np.float64)

    def field_and_jacobian(self,points):
        points=np.asarray(points)
        if self.arm=='jacobianode':
            with torch.no_grad():j=self.model(torch.tensor(points,dtype=torch.float64)).reshape(-1,2,2).numpy()
            return None,j
        result=self.worker.call('field_jac',points=points.tolist(),**self.arguments())
        return np.asarray(result['field']),np.asarray(result['jacobian'])

    def anchors(self,batch):
        if self.arm!='jacobianode':return self.field_and_jacobian(np.asarray(batch)[:,self.cfg['warmup']-1])[0]
        from .numerics import anchor_velocity
        tensor=torch.tensor(batch,dtype=torch.float64);w=self.cfg['warmup']
        with torch.no_grad():
            return anchor_velocity(self.model,tensor[:,:w],self.cfg['dt'],self.cfg['anchor_gauss_points']).numpy()
