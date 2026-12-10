"""Validate and summarize independent H1 Green-rollout interval runs."""
import argparse,csv,json
from pathlib import Path
import numpy as np

def main():
    parser=argparse.ArgumentParser(); parser.add_argument("root",type=Path); parser.add_argument("--output",type=Path)
    args=parser.parse_args(); root=args.root.resolve(); output=(args.output or root/"summary").resolve(); output.mkdir(parents=True,exist_ok=True)
    rows=[]
    for stage in ("NREM","REM"):
        for interval in range(1,9):
            name=f"{stage}_interval{interval:02d}"; arm=root/name/"seed-42/green_rollout"
            status=json.loads((arm/"status.json").read_text(encoding="utf-8")); metrics=json.loads((arm/"metrics.json").read_text(encoding="utf-8")); dynamics=np.load(arm/"dynamics.npz")
            finite_arrays=all(np.isfinite(dynamics[key]).all() for key in dynamics.files if dynamics[key].dtype.kind in "fci")
            rows.append({
                "stage":stage,"interval":interval,"status":status["status"],"epochs":metrics["epochs_completed"],
                "training_seconds":metrics["training_seconds"],"validation_raw_mse":metrics["val_raw_mse"],
                "test_raw_mse":metrics["test_raw_mse"],"test_scaled_mse":metrics["test_scaled_mse"],
                "test_zero_j_raw_mse":metrics["test_zero_j_raw_mse"],
                "test_improvement_over_zero_j_fraction":metrics["test_improvement_over_zero_j_fraction"],
                "prediction_finite_fraction":metrics["test_finite_fraction"],"dynamics_all_finite":finite_arrays,
            })
    if any(row["status"]!="complete" or row["prediction_finite_fraction"]!=1.0 or not row["dynamics_all_finite"] for row in rows):
        raise RuntimeError("At least one run is incomplete or non-finite")
    fields=list(rows[0]);
    with (output/"interval_metrics.csv").open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    stage_summary={}
    for stage in ("NREM","REM"):
        selected=[row for row in rows if row["stage"]==stage]
        stage_summary[stage]={key:{"mean":float(np.mean([row[key] for row in selected])),"median":float(np.median([row[key] for row in selected])),"std":float(np.std([row[key] for row in selected],ddof=1))} for key in ("test_raw_mse","test_scaled_mse","test_improvement_over_zero_j_fraction")}
    summary={"root":str(root),"number_of_runs":len(rows),"all_complete_and_finite":True,"stage_summary":stage_summary,"intervals":rows}
    (output/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    for index,(key,title) in enumerate((("test_raw_mse","Held-out raw MSE"),("test_scaled_mse","Held-out range-scaled MSE"))):
        for offset,(stage,color) in enumerate((("NREM","#4C78A8"),("REM","#E45756"))):
            values=[row[key] for row in rows if row["stage"]==stage]; x=np.arange(1,9)+(offset-.5)*.12
            axes[index].scatter(x,values,label=stage,color=color); axes[index].plot(x,values,color=color,alpha=.35)
        axes[index].set(xlabel="Interval",ylabel=title,title=title); axes[index].set_xticks(range(1,9)); axes[index].grid(alpha=.25)
    axes[0].legend(); fig.savefig(output/"interval_mse.png",dpi=200); plt.close(fig)
    print(json.dumps(summary,indent=2))

if __name__=="__main__": main()
