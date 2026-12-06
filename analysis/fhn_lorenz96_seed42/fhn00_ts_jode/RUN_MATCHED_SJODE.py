"""Run the selected matched sJODE condition on the archived trajectory data."""
import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import optax

from RUN_FHN_GPU_PILOT import jacobian_arm
from RUN_SJODE import load_trajectories
from experiments.exp05_fhn import system as fhn
from experiments.exp_lorenz96 import system as lorenz

p = argparse.ArgumentParser()
p.add_argument("--condition", required=True, choices=("fhn00", "fhn05", "lorenz"))
p.add_argument("--model", required=True, choices=("ts_jode", "sjode"))
p.add_argument("--dataset", required=True, type=Path)
p.add_argument("--output", required=True, type=Path)
p.add_argument("--steps", type=int, default=250000)
p.add_argument("--minutes", type=float, default=60)
p.add_argument("--check", action="store_true")
a = p.parse_args()
data, dt, digest = load_trajectories(a.dataset)
expected = {
    "fhn00": "4051f680e5fd82f5552f8c1c20ebad3773992f768717e157326bf328dbaca7e2",
    "fhn05": "69feb12d8c9dab305b9c91426ae20e082f04bfee1c12ffa07b09462245995ee2",
    "lorenz": "e824a325c3c90bd5b9ac986c6b0f905ad79dc34c142aa598d824d1ecdb88e44c",
}
if digest != expected[a.condition]:
    raise ValueError(f"Dataset hash mismatch for {a.condition}: {digest}")
if [len(data[s]["ids"]) for s in ("train", "val", "test")] != [26, 6, 8]:
    raise ValueError("Expected the archived 26/6/8 trajectory split")
jax.config.update("jax_enable_x64", True)
device = jax.devices("gpu")[0]
jax.config.update("jax_default_device", device)
is_fhn = a.condition.startswith("fhn")
ref = (fhn.jacobian, fhn.rhs) if is_fhn else (lorenz.jacobian, lorenz.rhs)
manifest = dict(benchmark="trajectory_npz", data_file=a.dataset.name, dt=dt,
                warmup=15, forecast_steps=10, window_stride=25, rollout_steps=100)
args = SimpleNamespace(
    arm="scaled_jacobianode", seed=42, cpu=False, check=a.check, steps=a.steps,
    max_minutes=a.minutes, plateau_patience=50, fixed_time_budget=True, main_run=a.output,
    checkpoint_every=10000, paper_training=not is_fhn, batch_size=16,
    noise_percent=5 if a.condition=="fhn05" else 0,
    reference="experiments.exp05_fhn.system" if is_fhn else "experiments.exp_lorenz96.system",
    jacobian_initialization="match-physical",
    jacobian_scaling="output_tau_rms" if a.model=="ts_jode" else "output_only",
)
if not a.check:
    a.output.mkdir(parents=True, exist_ok=False)
jacobian_arm(args, data, manifest, digest, device, jax, jnp, np, optax, reference=ref)
