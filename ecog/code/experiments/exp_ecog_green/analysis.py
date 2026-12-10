"""Transition integration and Green-response metrics."""
from __future__ import annotations

import csv
from pathlib import Path
import numpy as np
from scipy.linalg import expm


def select_start_indices(n_samples,dt,horizon,stride,boundary_margin=0.0,window_samples=None,window_boundary_exclusion=0.0):
    horizon_steps=round(horizon/dt); stride_steps=max(1,round(stride/dt)); margin_steps=max(0,round(boundary_margin/dt))
    if not np.isclose(horizon_steps*dt,horizon): raise ValueError("horizon_seconds must be an integer multiple of dt")
    candidates=np.arange(margin_steps,n_samples-horizon_steps-margin_steps,stride_steps,dtype=int)
    if window_samples and window_boundary_exclusion>0:
        exclusion=round(window_boundary_exclusion/dt); boundaries=np.arange(window_samples,n_samples,window_samples)
        candidates=np.asarray([s for s in candidates if np.all(np.abs(boundaries-s)>exclusion) and np.all(np.abs(boundaries-(s+horizon_steps))>exclusion)],dtype=int)
    if not len(candidates): raise ValueError("No valid Green start indices; reduce horizon/margins or stride")
    return candidates,horizon_steps


def integrate_transition(jacobians,dt,start,horizon_steps,method="expm_midpoint"):
    """Return Phi(s+tau,s), shape [horizon_steps+1, channel, channel]."""
    segment=np.asarray(jacobians[start:start+horizon_steps+1],dtype=np.float64)
    n=segment.shape[-1]; phi=np.empty((horizon_steps+1,n,n),dtype=np.float64); phi[0]=np.eye(n)
    for k in range(horizon_steps):
        if method=="expm_midpoint":
            phi[k+1]=expm(0.5*(segment[k]+segment[k+1])*dt)@phi[k]
        elif method=="rk4_linear":
            a=segment[k]; b=segment[k+1]; mid=0.5*(a+b); current=phi[k]
            k1=a@current; k2=mid@(current+0.5*dt*k1); k3=mid@(current+0.5*dt*k2); k4=b@(current+dt*k3)
            phi[k+1]=current+dt*(k1+2*k2+2*k3+k4)/6
        else: raise ValueError(f"Unknown integration method: {method}")
    return phi


def frozen_transition(jacobian_at_start,dt,horizon_steps):
    times=np.arange(horizon_steps+1)*dt
    return np.stack([expm(jacobian_at_start*t) for t in times])


def response_metrics(phi,dt,perturbation_amplitude=1.0,distances=None,epsilon=1e-15):
    """Metrics use matrix convention [receiver i, seed j]."""
    trapezoid = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    energy = trapezoid((phi * perturbation_amplitude) ** 2, dx=dt, axis=0)
    total=energy.sum(axis=0); off=energy.copy(); np.fill_diagonal(off,0.0); spread=off.sum(axis=0)
    ratio=np.zeros_like(off); valid=spread>epsilon; ratio[:,valid]=off[:,valid]/spread[None,valid]
    entropy=np.full(phi.shape[-1],np.nan)
    for seed in np.flatnonzero(valid):
        positive=ratio[:,seed]>0; entropy[seed]=np.exp(-np.sum(ratio[positive,seed]*np.log(ratio[positive,seed])))
    mean_distance=np.full(phi.shape[-1],np.nan)
    if distances is not None:
        distances=np.asarray(distances,float)
        if distances.shape!=energy.shape: raise ValueError("Distance matrix must be channel x channel")
        mean_distance[valid]=np.sum(ratio[:,valid]*distances[:,valid],axis=0)
    return {"energy":energy,"total_energy":total,"spread":spread,"ratio":ratio,"n_eff":entropy,"mean_distance":mean_distance}


def load_coordinates(path,channels):
    if path is None: return None,None
    rows={}
    with Path(path).open(newline="",encoding="utf-8-sig") as stream:
        reader=csv.DictReader(stream); required={"channel","x","y"}
        if not required.issubset(reader.fieldnames or []): raise ValueError(f"Coordinate CSV needs {sorted(required)}")
        for row in reader:
            coordinate=[float(row[axis]) for axis in ("x","y","z") if axis in row and row[axis] not in (None,"")]
            rows[int(row["channel"])]=coordinate
    missing=[int(channel) for channel in channels if int(channel) not in rows]
    if missing: raise ValueError(f"Coordinate CSV missing channels: {missing}")
    coordinates=np.asarray([rows[int(channel)] for channel in channels],float)
    if coordinates.ndim!=2 or coordinates.shape[1] not in (2,3): raise ValueError("Coordinates must consistently have 2 or 3 dimensions")
    delta=coordinates[:,None,:]-coordinates[None,:,:]
    return coordinates,np.sqrt(np.sum(delta**2,axis=-1))
