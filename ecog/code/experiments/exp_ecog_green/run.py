"""Run descriptive Green analysis from exported physical Jacobians; no GPU required."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

from .analysis import frozen_transition,integrate_transition,load_coordinates,response_metrics,select_start_indices

ROOT=Path(__file__).resolve().parents[3]


def resolve(path):
    if path is None: return None
    path=Path(path); return path if path.is_absolute() else (ROOT/path).resolve()


def write_json(path,value): path.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def file_hash(path):
    digest=hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""): digest.update(chunk)
    return digest.hexdigest()


def matrix_csv(path,matrix,channels):
    with path.open("w",newline="",encoding="utf-8") as stream:
        writer=csv.writer(stream); writer.writerow(["receiver\\seed",*channels])
        for channel,row in zip(channels,matrix,strict=True): writer.writerow([channel,*row])


def load_continuous_jacobian(arm_root,split):
    dynamics_path=arm_root/"dynamics.npz"; metadata_path=arm_root/"dynamics_metadata.json"
    with np.load(dynamics_path) as archive:
        jacobian=np.asarray(archive[f"{split}_physical_J"],float)
        channels=np.asarray(archive["channels"],int); within_time=np.asarray(archive["time_seconds"],float)
    metadata=json.loads(metadata_path.read_text(encoding="utf-8"))["splits"][split]
    starts=[int(item["start"]) for item in metadata]; expected=list(range(0,jacobian.shape[0]*jacobian.shape[1],jacobian.shape[1]))
    if starts!=expected: raise ValueError(f"{arm_root}: windows are not one ordered continuous epoch: {starts}")
    if not np.isfinite(jacobian).all(): raise ValueError(f"Non-finite physical Jacobian in {arm_root}")
    dt=float(np.median(np.diff(within_time)))
    return jacobian.reshape(-1,len(channels),len(channels)),channels,dt,dynamics_path,metadata_path


def analyze_arm(name,arm_root,output,cfg,coordinates,distances):
    split=cfg["input"]["split"]; jacobian,channels,dt,dynamics_path,metadata_path=load_continuous_jacobian(arm_root,split)
    green=cfg["green"]
    starts,horizon_steps=select_start_indices(len(jacobian),dt,float(green["horizon_seconds"]),float(green["start_stride_seconds"]),float(green["boundary_margin_seconds"]),int(green["window_samples"]),float(green["window_boundary_exclusion_seconds"]))
    transitions=[]; frozen=[]; time_metrics=[]; frozen_metrics=[]
    for start in starts:
        phi=integrate_transition(jacobian,dt,int(start),horizon_steps,green["integrator"])
        phi_frozen=frozen_transition(jacobian[start],dt,horizon_steps)
        transitions.append(phi); frozen.append(phi_frozen)
        time_metrics.append(response_metrics(phi,dt,float(green["perturbation_amplitude"]),distances,float(green["epsilon"])))
        frozen_metrics.append(response_metrics(phi_frozen,dt,float(green["perturbation_amplitude"]),distances,float(green["epsilon"])))
    phi=np.stack(transitions); phi_frozen=np.stack(frozen)
    stack=lambda rows,key:np.stack([row[key] for row in rows])
    energy=stack(time_metrics,"energy"); energy_frozen=stack(frozen_metrics,"energy")
    result={
        "start_indices":starts,"start_times_seconds":starts*dt,"tau_seconds":np.arange(horizon_steps+1)*dt,
        "phi_time_varying":phi,"phi_frozen":phi_frozen,"energy_time_varying":energy,"energy_frozen":energy_frozen,
        "ratio_time_varying":stack(time_metrics,"ratio"),"ratio_frozen":stack(frozen_metrics,"ratio"),
    }
    for key in ("total_energy","spread","n_eff","mean_distance"):
        result[key+"_time_varying"]=stack(time_metrics,key); result[key+"_frozen"]=stack(frozen_metrics,key)
    output.mkdir(parents=True,exist_ok=False); np.savez_compressed(output/"green_results.npz",**result)

    aggregate=green["aggregate"]
    reducer=np.median if aggregate=="median" else np.mean
    transition_matrix=reducer(phi[:,-1],axis=0); frozen_matrix=reducer(phi_frozen[:,-1],axis=0)
    energy_matrix=reducer(energy,axis=0); frozen_energy_matrix=reducer(energy_frozen,axis=0)
    matrix_csv(output/"transition_matrix.csv",transition_matrix,channels)
    matrix_csv(output/"transition_delta_matrix.csv",transition_matrix-np.eye(len(channels)),channels)
    matrix_csv(output/"transition_matrix_frozen.csv",frozen_matrix,channels)
    matrix_csv(output/"energy_matrix.csv",energy_matrix,channels)

    with (output/"metrics_by_start_seed.csv").open("w",newline="",encoding="utf-8") as stream:
        fields=["arm","method","start_index","start_seconds","seed_index","seed_channel","total_energy","spread","n_eff","mean_distance"]
        writer=csv.DictWriter(stream,fieldnames=fields); writer.writeheader()
        for method,rows in (("time_varying",time_metrics),("frozen",frozen_metrics)):
            for start,row in zip(starts,rows,strict=True):
                for seed,channel in enumerate(channels):
                    writer.writerow({"arm":name,"method":method,"start_index":int(start),"start_seconds":start*dt,"seed_index":seed,"seed_channel":int(channel),"total_energy":row["total_energy"][seed],"spread":row["spread"][seed],"n_eff":row["n_eff"][seed],"mean_distance":row["mean_distance"][seed]})
    with (output/"energy_ratio_by_start_pair.csv").open("w",newline="",encoding="utf-8") as stream:
        fields=["arm","method","start_index","start_seconds","receiver_index","receiver_channel","seed_index","seed_channel","energy","off_diagonal_energy_ratio"]
        writer=csv.DictWriter(stream,fieldnames=fields); writer.writeheader()
        for method,rows in (("time_varying",time_metrics),("frozen",frozen_metrics)):
            for start,row in zip(starts,rows,strict=True):
                for receiver,receiver_channel in enumerate(channels):
                    for seed,seed_channel in enumerate(channels):
                        writer.writerow({"arm":name,"method":method,"start_index":int(start),"start_seconds":start*dt,"receiver_index":receiver,"receiver_channel":int(receiver_channel),"seed_index":seed,"seed_channel":int(seed_channel),"energy":row["energy"][receiver,seed],"off_diagonal_energy_ratio":row["ratio"][receiver,seed]})

    final_error=np.linalg.norm(phi[:,-1]-phi_frozen[:,-1],axis=(1,2))/np.maximum(np.linalg.norm(phi[:,-1],axis=(1,2)),float(green["epsilon"]))
    summary={
        "arm":name,"channels":channels.tolist(),"split":split,"samples":len(jacobian),"dt":dt,"horizon_seconds":horizon_steps*dt,"start_count":len(starts),"start_stride_seconds":green["start_stride_seconds"],"integrator":green["integrator"],"aggregate":aggregate,
        "coordinate_distance_available":distances is not None,"frozen_final_relative_frobenius_error":{"median":float(np.median(final_error)),"mean":float(np.mean(final_error)),"max":float(np.max(final_error))},
        "input_sha256":{"dynamics.npz":file_hash(dynamics_path),"dynamics_metadata.json":file_hash(metadata_path)},
    }
    write_json(output/"summary.json",summary)
    make_arm_figures(output,name,channels,result,transition_matrix,energy_matrix,green,distances is not None)
    return summary,result


def make_arm_figures(output,name,channels,result,transition,energy,cfg,has_distance):
    import matplotlib.pyplot as plt
    labels=[str(x) for x in channels]; epsilon=float(cfg["epsilon"])
    fig,axes=plt.subplots(1,3,figsize=(18,5),constrained_layout=True)
    limit=np.percentile(np.abs(transition),99) or 1.0
    image=axes[0].imshow(transition,cmap="RdBu_r",vmin=-limit,vmax=limit); fig.colorbar(image,ax=axes[0],label="Phi(H)")
    delta=transition-np.eye(len(labels)); delta_limit=np.percentile(np.abs(delta),99) or 1.0
    image=axes[1].imshow(delta,cmap="RdBu_r",vmin=-delta_limit,vmax=delta_limit); fig.colorbar(image,ax=axes[1],label="Phi(H) - I")
    off_energy=energy.copy(); np.fill_diagonal(off_energy,np.nan); log_energy=np.log10(off_energy+epsilon)
    image=axes[2].imshow(log_energy,cmap="magma"); fig.colorbar(image,ax=axes[2],label="log10 off-diagonal energy")
    titles=(f"{name}: aggregate transition",f"{name}: induced transition (identity removed)",f"{name}: off-diagonal response energy")
    for ax,title in zip(axes,titles,strict=True):
        ax.set(title=title,xlabel="Seed channel",ylabel="Receiver channel"); ax.set_xticks(range(len(labels)),labels,rotation=45); ax.set_yticks(range(len(labels)),labels)
    fig.savefig(output/"transition_and_energy.png",dpi=180); plt.close(fig)

    metric_names=[("total_energy","Total response energy"),("spread","Off-diagonal spread"),("n_eff","Effective channel count")]
    if has_distance: metric_names.append(("mean_distance","Energy-weighted distance"))
    fig,axes=plt.subplots(len(metric_names),1,figsize=(12,3*len(metric_names)),constrained_layout=True,squeeze=False)
    for ax,(key,title) in zip(axes[:,0],metric_names,strict=True):
        values=result[key+"_time_varying"]; ax.boxplot([values[:,i][np.isfinite(values[:,i])] for i in range(len(labels))],tick_labels=labels,showfliers=False); ax.set(ylabel=title,xlabel="Seed channel")
    fig.savefig(output/"seed_metrics.png",dpi=180); plt.close(fig)

    norms=np.linalg.norm(result["phi_time_varying"],axis=2); median=np.median(norms,axis=0)
    fig,ax=plt.subplots(figsize=(10,5),constrained_layout=True)
    for seed,label in enumerate(labels): ax.plot(result["tau_seconds"],median[:,seed],label=label,linewidth=1)
    ax.set(xlabel="Tau (s)",ylabel="Median response L2 norm",title=f"{name}: response magnitude by seed"); ax.legend(ncol=4,title="Seed",fontsize=8)
    fig.savefig(output/"response_timecourses.png",dpi=180); plt.close(fig)

    error=np.linalg.norm(result["phi_time_varying"]-result["phi_frozen"],axis=(2,3))/np.maximum(np.linalg.norm(result["phi_time_varying"],axis=(2,3)),epsilon)
    fig,ax=plt.subplots(figsize=(8,4),constrained_layout=True); ax.plot(result["tau_seconds"],np.median(error,axis=0)); ax.set(xlabel="Tau (s)",ylabel="Median relative Frobenius error",title=f"{name}: Frozen-J approximation error")
    fig.savefig(output/"frozen_j_error.png",dpi=180); plt.close(fig)


def comparison_figure(output,channels,arm_results):
    import matplotlib.pyplot as plt
    keys=[("total_energy_time_varying","Total energy"),("spread_time_varying","Spread"),("n_eff_time_varying","N_eff")]
    if all(np.isfinite(result["mean_distance_time_varying"]).any() for result in arm_results.values()): keys.append(("mean_distance_time_varying","Mean distance"))
    fig,axes=plt.subplots(len(keys),1,figsize=(12,3*len(keys)),constrained_layout=True,squeeze=False); x=np.arange(len(channels))
    n_arms=len(arm_results); width=min(.7/max(n_arms,1),.35); offsets=(np.arange(n_arms)-(n_arms-1)/2)*width
    for ax,(key,label) in zip(axes[:,0],keys,strict=True):
        for offset,(arm,result) in zip(offsets,arm_results.items(),strict=True): ax.bar(x+offset,np.nanmedian(result[key],axis=0),width,label=arm)
        ax.set(ylabel=label,xticks=x,xticklabels=[str(c) for c in channels]); ax.legend()
    fig.savefig(output/"model_metric_comparison.png",dpi=180); plt.close(fig)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--config",type=Path,default=Path(__file__).parent/"configs"/"rem_interval18.json"); parser.add_argument("--output",type=Path); args=parser.parse_args()
    cfg=json.loads(args.config.read_text(encoding="utf-8")); input_root=resolve(cfg["input"]["interval_root"]); output=resolve(args.output or cfg["output_root"])
    if output.exists(): raise FileExistsError(f"Output already exists: {output}")
    arm_roots={name:input_root/cfg["input"]["arms"][name] for name in cfg["input"]["arms"]}
    first=np.load(next(iter(arm_roots.values()))/"dynamics.npz"); channels=np.asarray(first["channels"],int); first.close()
    coordinate_path=resolve(cfg["coordinates"]["csv_path"]); coordinates,distances=load_coordinates(coordinate_path,channels)
    if cfg["coordinates"]["required"] and distances is None: raise ValueError("coordinates.required=true but csv_path is null")
    output.mkdir(parents=True); write_json(output/"config.json",cfg)
    if coordinates is not None: np.savez(output/"coordinates_and_distances.npz",coordinates=coordinates,distances=distances,channels=channels)
    summaries={}; results={}
    for name,arm_root in arm_roots.items(): summaries[name],results[name]=analyze_arm(name,arm_root,output/name,cfg,coordinates,distances)
    comparison_figure(output,channels,results); write_json(output/"summary.json",{"interval_root":str(input_root),"output":str(output),"arms":summaries,"inference":"descriptive single-interval analysis; no start-point independence or bout-level confidence interval is claimed"})
    print(f"Green results: {output}")


if __name__=="__main__": main()
