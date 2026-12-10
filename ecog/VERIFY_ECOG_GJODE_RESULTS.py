"""Validate completed ECoG gJODE outputs without generating figures."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

EXPECTED_SOURCE="c4bd465efb0c7e1a78caa76f75d63f105f520c93"

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def finite_npz(path):
    with np.load(path) as data:
        shapes={name:list(data[name].shape) for name in data.files}
        finite={name:bool(np.isfinite(data[name]).all()) for name in data.files}
    return shapes,finite

def validate_job(job_root):
    arm=job_root/"seed-42/gjode"
    status=read_json(arm/"status.json"); metrics=read_json(arm/"metrics.json")
    source=read_json(job_root/"source_revision.json")
    if status.get("status")!="complete": raise ValueError(f"Incomplete: {job_root}")
    if metrics.get("arm")!="gjode" or metrics.get("jacobian_scaling_mode")!="none":
        raise ValueError(f"Wrong model identity: {job_root}")
    if metrics.get("trajectory_solver")!="green_velocity_rk38":
        raise ValueError(f"Wrong solver: {job_root}")
    if source.get("commit")!=EXPECTED_SOURCE: raise ValueError(f"Wrong source: {job_root}")
    pred_shapes,pred_finite=finite_npz(arm/"predictions.npz")
    dyn_shapes,dyn_finite=finite_npz(arm/"dynamics.npz")
    if not all(pred_finite.values()) or not all(dyn_finite.values()):
        raise FloatingPointError(f"Non-finite output: {job_root}")
    with (arm/"history.csv").open(newline="",encoding="utf-8") as stream:
        history=list(csv.DictReader(stream))
    numeric=("train_loss","train_trajectory_loss","train_loop_loss","val_raw_mse","seconds")
    if not history or not np.isfinite([[float(row[key]) for key in numeric] for row in history]).all():
        raise FloatingPointError(f"Non-finite history: {job_root}")
    best_history=min(float(row["val_raw_mse"]) for row in history)
    if not np.isclose(best_history,metrics["best_validation_raw_mse"],rtol=1e-12,atol=1e-9):
        raise ValueError(f"Best-validation mismatch: {job_root}")
    with np.load(arm/"dynamics.npz") as dynamics:
        jac=np.asarray(dynamics["test_physical_J"])
        matrix=jac.reshape(-1,jac.shape[-2],jac.shape[-1])
        diagonal=np.zeros_like(matrix)
        indices=np.arange(matrix.shape[-1]); diagonal[:,indices,indices]=matrix[:,indices,indices]
        total=float(np.linalg.norm(matrix)); off=float(np.linalg.norm(matrix-diagonal))
        off_fraction=off/total if total else 0.0
        alpha=np.trace(matrix,axis1=1,axis2=2).mean()/matrix.shape[-1]
        identity=np.eye(matrix.shape[-1])*alpha
        identity_distance=float(np.linalg.norm(matrix-identity)/total) if total else 0.0
    if total==0 or off_fraction<1e-3 or identity_distance<1e-3:
        raise ValueError(f"Degenerate Jacobian: {job_root}")
    return {
        "job":job_root.name,"epochs":metrics["epochs_completed"],
        "training_seconds":metrics["training_seconds"],
        "val_raw_mse":metrics["val_raw_mse"],"test_raw_mse":metrics["test_raw_mse"],
        "test_scaled_mse":metrics["test_scaled_mse"],
        "test_improvement_over_zero_j_fraction":metrics["test_improvement_over_zero_j_fraction"],
        "test_finite_fraction":metrics["test_finite_fraction"],
        "physical_j_frobenius_norm":total,"physical_j_off_diagonal_fraction":off_fraction,
        "physical_j_identity_distance":identity_distance,
        "prediction_shapes":pred_shapes,"dynamics_shapes":dyn_shapes,
    }

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("job_roots",type=Path,nargs="+")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args(); rows=[validate_job(path.resolve()) for path in args.job_roots]
    result={"source_commit":EXPECTED_SOURCE,"all_valid":True,"jobs":rows}
    text=json.dumps(result,indent=2)+"\n"
    if args.output: args.output.write_text(text,encoding="utf-8")
    print(text,end="")

if __name__=="__main__": main()
