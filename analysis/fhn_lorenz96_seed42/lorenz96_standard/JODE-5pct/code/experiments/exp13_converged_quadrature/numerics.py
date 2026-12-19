"""Same JacobianODE integrals, evaluated by differentiable piecewise Gaussian rules."""
from functools import lru_cache
import numpy as np


@lru_cache(maxsize=16)
def gaussian_arrays(points):
    x,w=np.polynomial.legendre.leggauss(points)
    return (x+1)/2,w/2


def line_increment(model,anchor,query,points):
    x,w=gaussian_arrays(points);nodes=query.new_tensor(x);weights=query.new_tensor(w)
    delta=query-anchor
    path=anchor[...,None,:]+nodes[:,None]*delta[...,None,:]
    matrices=model(path).reshape(*path.shape[:-1],2,2)
    values=(matrices@delta[...,None,:,None]).squeeze(-1)
    return (values*weights[:,None]).sum(dim=-2)


def anchor_velocity(model,prefix,dt,points):
    import torch
    from JacobianODE.jacobians.jacobianODE import generate_pw_spline
    # Fubini: integral_s [integral_r=s..T J(c(r))c'(r) dr] ds
    # equals integral_r=0..T r J(c(r))c'(r) dr.
    times=torch.arange(prefix.shape[-2],dtype=prefix.dtype,device=prefix.device)*dt
    curve,derivative=generate_pw_spline(prefix,time_vals=times)
    x,w=gaussian_arrays(points)
    nodes=(times[:-1,None]+dt*prefix.new_tensor(x)).reshape(-1)
    weights=(prefix.new_ones(len(times)-1,1)*dt*prefix.new_tensor(w)).reshape(-1)
    states=curve(nodes);velocity=derivative(nodes)
    matrices=model(states).reshape(*states.shape[:-1],2,2)
    integrand=(matrices@velocity[...,None]).squeeze(-1)
    integral=(integrand*(nodes*weights)[:,None]).sum(dim=-2)
    return (prefix[:,-1]-prefix[:,0]+integral)/(times[-1]-times[0])


def predict(model,batch,cfg,alpha=0.):
    import torch
    from torchdiffeq import odeint
    w=cfg['warmup'];prefix=batch[:,:w];anchor=prefix[:,-1]
    base=anchor_velocity(model,prefix,cfg['dt'],cfg['anchor_gauss_points'])
    field=lambda t,z:base+line_increment(model,anchor,z,cfg['line_gauss_points'])
    steps=batch.shape[1]-w;dt=cfg['dt'];options={'step_size':dt/cfg['rk4_substeps']}
    if alpha==0.:
        times=torch.arange(steps+1,dtype=batch.dtype,device=batch.device)*dt
        future=odeint(field,anchor,times,method='rk4',options=options)[1:].movedim(0,1)
    else:
        state=anchor;predictions=[]
        times=batch.new_tensor([0.,dt])
        for step in range(steps):
            value=odeint(field,state,times,method='rk4',options=options)[-1]
            predictions.append(value);state=(1-alpha)*value+alpha*batch[:,w+step]
        future=torch.stack(predictions,dim=1)
    return torch.cat((prefix,future),dim=1)


def loop_loss(model,batch,points,vertices=20):
    from JacobianODE.jacobians.lightning_base import make_loops
    loops=make_loops(batch,batch.shape[0],vertices)
    residual=line_increment(model,loops[:,:-1],loops[:,1:],points).sum(dim=1)
    return residual.square().mean()
