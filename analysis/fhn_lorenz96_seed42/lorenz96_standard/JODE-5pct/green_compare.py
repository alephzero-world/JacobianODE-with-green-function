"""Compare 0% and 5% JODE Green errors on the same 24 clean L96 paths."""
import argparse
import csv
from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument("--archive", type=Path, required=True, help="clean JODE predictions.npz")
parser.add_argument("--noisy", type=Path, required=True, help="5% JODE predictions.npz")
parser.add_argument("--reference", type=Path, required=True, help="archived green_all_horizons.csv")
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()

def load(path):
    with np.load(path, allow_pickle=False) as p:
        return [p[k].copy() for k in ("jacobian_states", "jacobian_true", "jacobian_pred")]
clean = load(args.archive)
noisy = load(args.noisy)
for a,b in zip(clean[:2],noisy[:2]):
    np.testing.assert_allclose(a,b,rtol=0,atol=1e-14)
assert clean[0].shape == (9600,12)

def paths(j):
    a = j.reshape(8,1200,12,12)
    return np.stack([a[i,k:k+201] for i in range(8) for k in (100,500,900)])

def exp_small(a):
    from scipy.linalg import expm
    if np.linalg.norm(a,ord=np.inf,axis=(-2,-1)).max() > .25:
        return expm(a)
    term = np.broadcast_to(np.eye(12),a.shape).copy()
    out = term.copy()
    for k in range(1,13):
        term = term @ a / k
        out += term
    return out

def propagate(a):
    phi = np.broadcast_to(np.eye(12),(24,12,12)).copy()
    out = np.empty((200,24,12,12))
    dt = 0.017952179880842408
    for step in range(200):
        delta = a[:,step+1]-a[:,step]
        for substep in range(32):
            matrix = (a[:,step]+((substep+.5)/32)*delta)*(dt/32)
            phi = exp_small(matrix) @ phi
        out[step] = phi
    return out
truth = propagate(paths(clean[1]))
pred0 = propagate(paths(clean[2]))
pred5 = propagate(paths(noisy[2]))
def error(pred):
    return 100*np.linalg.norm((pred-truth).reshape(200,-1),axis=1)/np.linalg.norm(truth.reshape(200,-1),axis=1)
e0,e5 = error(pred0),error(pred5)
with args.reference.open(encoding="utf-8-sig",newline="") as f:
    rows = [r for r in csv.DictReader(f) if r["model"]=="JODE"]
rows.sort(key=lambda r:int(r["horizon_steps"]))
assert [int(r["horizon_steps"]) for r in rows]==list(range(1,201))
np.testing.assert_allclose(e0,[float(r["green_relative_frobenius_error_percent"]) for r in rows],rtol=1e-9,atol=1e-9)
args.output.mkdir(parents=True,exist_ok=True)
with (args.output/"green_noise_comparison.csv").open("w",encoding="utf-8",newline="") as f:
    w=csv.writer(f);w.writerow(["step","time","jode_0pct","jode_5pct"])
    w.writerows((i,i*.017952179880842408,e0[i-1],e5[i-1]) for i in range(1,201))
fig,ax=plt.subplots(figsize=(6.2,3.7),layout="constrained")
x=np.arange(1,201)
ax.plot(x,e0,color="#2862a3",label="JODE, 0% training noise")
ax.plot(x,e5,color="#d2762d",linestyle="--",label="JODE, 5% training noise")
ax.axhline(100,color="gray",linestyle=":",lw=1,label="Zero-response baseline")
ax.set(yscale="log",xlim=(1,200),xlabel="Horizon (steps)",ylabel="Pooled Green response error (%)",title="Uniform-rate Lorenz–96, 12D")
ax.set_xticks([1,50,100,150,200]);ax.grid(axis="y",alpha=.2);ax.legend(frameon=False,fontsize=9)
for ext in ("png","pdf"): fig.savefig(args.output/("green_noise_comparison."+ext),dpi=220)
for i in (1,5,10,50,100,200): print(f"step {i:3}: 0%={e0[i-1]:.6g}%  5%={e5[i-1]:.6g}%")
print("Validated archived 0% curve over all 200 horizons.")
