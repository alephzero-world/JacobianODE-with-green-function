"""Dimension-generic JAX model, path integration and training."""
import math
import numpy as np
from scipy.interpolate import CubicSpline

ARMS={
    "jode":"none",
    "sode":"output_only",
    # Backward-compatible name used by the completed ECoG experiments.
    # This is the scaled Green-rollout model (gsJODE), not gJODE.
    "green_rollout":"output_only",
    # Green rollout with the vanilla, unscaled Jacobian head.
    "gjode":"none",
}
GREEN_ARMS=frozenset(("green_rollout","gjode"))
def initialize(seed,dimension,widths,jnp):
    rng=np.random.default_rng(seed); sizes=(dimension,*widths,dimension*dimension); layers=[]
    for index,(n,m) in enumerate(zip(sizes[:-1],sizes[1:],strict=True)):
        bound=1/math.sqrt(n)
        if index+2==len(sizes):
            # Physical ECoG coordinates can be O(10^3).  Starting the
            # Jacobian head at zero prevents an untrained RK rollout from
            # overflowing, while preserving identical parameters for JODE
            # and sODE.  The head receives a nonzero gradient immediately.
            weight=np.zeros((n,m)); bias=np.zeros(m)
        else:
            weight=rng.uniform(-bound,bound,(n,m)); bias=rng.uniform(-bound,bound,m)
        layers.append({"w":jnp.asarray(weight),"b":jnp.asarray(bias)})
    return tuple(layers)

def matrix(params,x,scale,mode,jax,jnp,normalized=False):
    y=x
    for i,layer in enumerate(params):
        y=y@layer["w"]+layer["b"]
        if i+1<len(params): y=jax.nn.silu(y)
    d=x.shape[-1]; y=y.reshape(*x.shape[:-1],d,d)
    if mode=="none": return y
    if mode=="output_only":
        # In physical coordinates sODE uses J_x = D A.  If the trajectory
        # coordinate is z=D^-1(x-c), the ODE must instead use
        # J_z=D^-1 J_x D=A D, hence column (not row) scaling.
        scale=jnp.asarray(scale)
        return y*scale[...,None,:] if normalized else y*scale[..., :,None]
    raise ValueError(mode)

def gauss(n):
    x,w=np.polynomial.legendre.leggauss(n); return (x+1)/2,w/2
def prepare(windows,dt,warmup,n):
    nodes,weights=gauss(n); knots=np.arange(warmup)*dt
    times=(knots[:-1,None]+dt*nodes).reshape(-1); iw=times*np.tile(dt*weights,warmup-1)
    states=[]; velocities=[]
    for window in windows:
        spline=CubicSpline(knots,window[:warmup],axis=0,bc_type="natural")
        states.append(spline(times)); velocities.append(spline(times,1)*iw[:,None])
    return windows,np.asarray(states),np.asarray(velocities)

def predictor(jacobian,dt,warmup,line_points,substeps,jax,jnp):
    nodes0,weights0=gauss(line_points); nodes,weights=jnp.asarray(nodes0),jnp.asarray(weights0)
    def increment(p,a,x):
        delta=x-a; shape=(1,)*(delta.ndim-1)+(len(nodes0),1)
        points=a[...,None,:]+nodes.reshape(shape)*delta[...,None,:]
        return jnp.einsum("...qij,...j,q->...i",jacobian(p,points),delta,weights)
    def predict(p,prepared,alpha=0.):
        batch,states,wv=prepared; anchor=batch[:,warmup-1]
        velocity=(anchor-batch[:,0]+jnp.einsum("bqij,bqj->bi",jacobian(p,states),wv))/((warmup-1)*dt)
        def obs(current,target):
            h=dt/substeps
            def rk(_,z):
                f=lambda q: velocity+increment(p,anchor,q)
                k1=f(z); k2=f(z+h*k1/2); k3=f(z+h*k2/2); k4=f(z+h*k3)
                return z+h*(k1+2*k2+2*k3+k4)/6
            pred=jax.lax.fori_loop(0,substeps,rk,current)
            return (1-alpha)*pred+alpha*target,pred
        _,future=jax.lax.scan(obs,anchor,batch[:,warmup:].swapaxes(0,1))
        return jnp.concatenate((batch[:,:warmup],future.swapaxes(0,1)),axis=1)
    def field(p,prepared,points):
        batch,states,wv=prepared; anchor=batch[:,warmup-1]
        velocity=(anchor-batch[:,0]+jnp.einsum("bqij,bqj->bi",jacobian(p,states),wv))/((warmup-1)*dt)
        return velocity[:,None,:]+increment(p,anchor[:,None,:],points)
    return predict,increment,field

def green_predictor(jacobian,dt,warmup,line_points,substeps,jax,jnp):
    """Predict channels by integrating z'=u and u'=J_z(z)u.

    The state remains the measured channel vector.  ``u`` is its coordinate
    velocity, initialized from the same warmup path identity as JODE/sODE.
    During training, teacher forcing blends both the propagated position and
    the velocity reconstructed at that corrected position.  Validation and
    test use alpha=0 and therefore continue both predictions freely.
    """
    if substeps<1: raise ValueError("Green rollout substeps must be positive")
    nodes0,weights0=gauss(line_points); nodes,weights=jnp.asarray(nodes0),jnp.asarray(weights0)
    def increment(p,a,x):
        delta=x-a; shape=(1,)*(delta.ndim-1)+(len(nodes0),1)
        points=a[...,None,:]+nodes.reshape(shape)*delta[...,None,:]
        return jnp.einsum("...qij,...j,q->...i",jacobian(p,points),delta,weights)
    def initial_velocity(p,batch,states,wv):
        anchor=batch[:,warmup-1]
        return (anchor-batch[:,0]+jnp.einsum("bqij,bqj->bi",jacobian(p,states),wv))/((warmup-1)*dt)
    def integrate_observation(p,current):
        h=dt/substeps
        def rhs(value):
            position,velocity=value[:,0],value[:,1]
            acceleration=jnp.einsum("bij,bj->bi",jacobian(p,position),velocity)
            return jnp.stack((velocity,acceleration),axis=1)
        def rk38(_,value):
            k1=rhs(value); k2=rhs(value+h*k1/3)
            k3=rhs(value+h*(k2-k1/3)); k4=rhs(value+h*(k1-k2+k3))
            return value+h*(k1+3*k2+3*k3+k4)/8
        return jax.lax.fori_loop(0,substeps,rk38,current)
    def rollout(p,prepared,alpha=0.):
        batch,states,wv=prepared; anchor=batch[:,warmup-1]
        velocity0=initial_velocity(p,batch,states,wv)
        def obs(current,target):
            propagated=integrate_observation(p,current)
            position,velocity=propagated[:,0],propagated[:,1]
            corrected_position=(1-alpha)*position+alpha*target
            reconstructed_velocity=velocity0+increment(p,anchor,corrected_position)
            corrected_velocity=(1-alpha)*velocity+alpha*reconstructed_velocity
            corrected=jnp.stack((corrected_position,corrected_velocity),axis=1)
            return corrected,propagated
        initial=jnp.stack((anchor,velocity0),axis=1)
        _,future=jax.lax.scan(obs,initial,batch[:,warmup:].swapaxes(0,1))
        future=future.swapaxes(0,1)
        return future[:,:,0],future[:,:,1]
    def predict(p,prepared,alpha=0.):
        batch=prepared[0]; positions,_=rollout(p,prepared,alpha)
        return jnp.concatenate((batch[:,:warmup],positions),axis=1)
    def velocities(p,prepared):
        return rollout(p,prepared,0.)[1]
    def field(p,prepared,points):
        batch,states,wv=prepared; anchor=batch[:,warmup-1]
        velocity=initial_velocity(p,batch,states,wv)
        return velocity[:,None,:]+increment(p,anchor[:,None,:],points)
    return predict,increment,field,velocities
