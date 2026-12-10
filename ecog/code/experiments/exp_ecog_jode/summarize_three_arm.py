"""Summarize and plot a completed JODE/sJODE/Green-rollout comparison."""
import argparse,csv,json
from pathlib import Path
import numpy as np

ARMS=("jode","sode","green_rollout")

def matrix_summary(array):
    a=np.asarray(array,dtype=np.float64)
    n=a.shape[-1]; flat=a.reshape(-1,n,n); eye=np.eye(n)
    diagonal=np.diagonal(flat,axis1=-2,axis2=-1)
    off=flat.copy(); index=np.arange(n); off[:,index,index]=0
    total_norm=np.linalg.norm(flat,axis=(1,2)); off_norm=np.linalg.norm(off,axis=(1,2))
    identity_distance=np.linalg.norm(flat-eye,axis=(1,2))/np.linalg.norm(eye)
    eigenvalues=np.linalg.eigvals(flat)
    return {
        "finite_fraction":float(np.isfinite(flat).mean()),
        "mean_frobenius_norm":float(np.mean(total_norm)),
        "mean_absolute_diagonal":float(np.mean(np.abs(diagonal))),
        "mean_absolute_off_diagonal":float(np.mean(np.abs(off[:,~np.eye(n,dtype=bool)]))),
        "mean_off_diagonal_frobenius_fraction":float(np.mean(off_norm/np.maximum(total_norm,np.finfo(float).tiny))),
        "mean_relative_distance_from_identity":float(np.mean(identity_distance)),
        "temporal_element_std":float(np.mean(np.std(flat,axis=0))),
        "maximum_real_eigenvalue":float(np.max(eigenvalues.real)),
        "minimum_real_eigenvalue":float(np.min(eigenvalues.real)),
    }

def read_history(path):
    with path.open(newline="",encoding="utf-8") as stream:
        rows=list(csv.DictReader(stream))
    return {key:np.asarray([float(row[key]) for row in rows]) for key in rows[0]}

def summarize(root):
    root=Path(root); result={"root":str(root),"arms":{}}
    for arm in ARMS:
        directory=root/"seed-42"/arm
        metrics=json.loads((directory/"metrics.json").read_text(encoding="utf-8"))
        history=read_history(directory/"history.csv")
        dynamics=np.load(directory/"dynamics.npz")
        raw=np.concatenate((dynamics["val_raw_A"],dynamics["test_raw_A"]),axis=0)
        physical=np.concatenate((dynamics["val_physical_J"],dynamics["test_physical_J"]),axis=0)
        result["arms"][arm]={
            "epochs_completed":metrics["epochs_completed"],
            "training_seconds":metrics["training_seconds"],
            "best_validation_raw_mse":metrics["best_validation_raw_mse"],
            "test_raw_mse":metrics["test_raw_mse"],
            "test_scaled_mse":metrics["test_scaled_mse"],
            "test_improvement_over_zero_j_fraction":metrics["test_improvement_over_zero_j_fraction"],
            "prediction_finite_fraction":metrics["test_finite_fraction"],
            "best_validation_epoch":int(history["epoch"][np.argmin(history["val_raw_mse"])]),
            "initial_validation_raw_mse":float(history["val_raw_mse"][0]),
            "final_validation_raw_mse":float(history["val_raw_mse"][-1]),
            "raw_A":matrix_summary(raw),
            "physical_J":matrix_summary(physical),
        }
    return result

def plot(root,output):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    root=Path(root); output=Path(output); output.mkdir(parents=True,exist_ok=True)
    colors={"jode":"#4C78A8","sode":"#F58518","green_rollout":"#54A24B"}
    fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    for arm in ARMS:
        history=read_history(root/"seed-42"/arm/"history.csv")
        axes[0].plot(history["epoch"],history["train_trajectory_loss"],label=arm,color=colors[arm])
        axes[1].plot(history["epoch"],history["val_raw_mse"],label=arm,color=colors[arm])
    axes[0].set(xlabel="Epoch",ylabel="Normalized trajectory loss",title="Training trajectory loss",yscale="log")
    axes[1].set(xlabel="Epoch",ylabel="Raw validation MSE",title="Validation learning curve",yscale="log")
    for axis in axes: axis.grid(alpha=.25); axis.legend()
    fig.savefig(output/"learning_curves.png",dpi=200); plt.close(fig)

    summaries=summarize(root); x=np.arange(len(ARMS))
    fig,axes=plt.subplots(1,2,figsize=(9,4),constrained_layout=True)
    axes[0].bar(x,[summaries["arms"][a]["test_raw_mse"] for a in ARMS],color=[colors[a] for a in ARMS])
    axes[1].bar(x,[summaries["arms"][a]["test_scaled_mse"] for a in ARMS],color=[colors[a] for a in ARMS])
    for axis,title,ylabel in zip(axes,("Raw MSE","Range-scaled MSE"),("Test raw MSE","Test scaled MSE"),strict=True):
        axis.set_xticks(x,ARMS,rotation=20); axis.set_title(title); axis.set_ylabel(ylabel); axis.grid(axis="y",alpha=.25)
    fig.savefig(output/"mse_comparison.png",dpi=200); plt.close(fig)
    (output/"three_arm_summary.json").write_text(json.dumps(summaries,indent=2)+"\n",encoding="utf-8")
    return summaries

def main():
    parser=argparse.ArgumentParser(); parser.add_argument("root",type=Path); parser.add_argument("--output",type=Path)
    args=parser.parse_args(); output=args.output or args.root/"comparison"
    print(json.dumps(plot(args.root,output),indent=2))

if __name__=="__main__": main()
