"""Assemble the final H1 NREM/REM comparison for four JacobianODE variants."""
from __future__ import annotations

import argparse
import csv
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile

import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parent
STAGES={"NREM":("NREM_interval01","NREM_interval02","NREM_interval03","NREM_interval04"),"REM":("REM_interval01","REM_interval02","REM_interval03","REM_interval18")}
METHODS=("jode","sode","sgjode","gjode")
LABELS={"jode":"JODE","sode":"sJODE","sgjode":"sgJODE","gjode":"gJODE"}
COLORS={"jode":"#3366AA","sode":"#E68613","sgjode":"#2A9D8F","gjode":"#C44E52"}

def read_json(path:Path): return json.loads(path.read_text(encoding="utf-8"))
def write_rows(path:Path,rows:list[dict]):
    with path.open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
def load_module(path:Path,name:str):
    spec=importlib.util.spec_from_file_location(name,path)
    if spec is None or spec.loader is None: raise ImportError(path)
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module); return module
def invoke(module,args:list[str]):
    previous=sys.argv
    try:
        sys.argv=[Path(module.__file__).name,*args]; result=module.main()
        if result not in (None,0): raise RuntimeError(result)
    finally: sys.argv=previous
def copy_green_inputs(source:Path,destination:Path):
    """Copy only the compact inputs consumed by stage and Circos aggregators."""
    destination.mkdir(parents=True)
    for filename in ("summary.json","transition_matrix.csv","energy_matrix.csv","metrics_by_start_seed.csv"):
        shutil.copy2(source/filename,destination/filename)

class LegacyTraining:
    def __init__(self,subset:Path,rem18:Path):
        self.subset=tarfile.open(subset,"r:gz"); self.rem18=tarfile.open(rem18,"r:gz")
    def close(self): self.subset.close(); self.rem18.close()
    def bytes(self,name:str,arm:str,filename:str)->bytes:
        if name=="REM_interval18": archive,path=self.rem18,f"ecog-rem18-clip-1e-1/seed-42/{arm}/{filename}"
        else: archive,path=self.subset,f"ecog-subset-9-c8167ee/{name}/seed-42/{arm}/{filename}"
        member=archive.extractfile(path)
        if member is None: raise FileNotFoundError(f"{name}/{arm}/{filename}")
        return member.read()
    def json(self,name,arm,filename): return json.loads(self.bytes(name,arm,filename))
    def history(self,name,arm):
        return np.genfromtxt(io.StringIO(self.bytes(name,arm,"history.csv").decode()),delimiter=",",names=True)

def direct_training_root(method,name,sg_root,g_root):
    if method=="sgjode": return (sg_root/"h1-green-rem18-d6349d4" if name=="REM_interval18" else sg_root/"h1-green-16-f1aa69e"/name)/"seed-42/green_rollout"
    if method=="gjode": return g_root/name/"seed-42/gjode"
    raise ValueError(method)

def plot_performance(rows,output):
    fig,axes=plt.subplots(1,3,figsize=(17,5.5),constrained_layout=True)
    specs=(("test_raw_mse","Test raw MSE"),("test_scaled_mse","Test range-scaled MSE"),("test_improvement_over_zero_j_percent","Improvement over zero-J (%)"))
    width=.18; stage_x=np.arange(2)
    for ax,(key,title) in zip(axes,specs,strict=True):
        for index,method in enumerate(METHODS):
            centers=[]
            for stage_index,stage in enumerate(("NREM","REM")):
                values=np.asarray([r[key] for r in rows if r["method"]==LABELS[method] and r["stage"]==stage])
                x=stage_x[stage_index]+(index-1.5)*width; centers.append(values.mean())
                ax.bar(x,values.mean(),width,color=COLORS[method],alpha=.82,label=LABELS[method] if stage_index==0 else None)
                ax.scatter(np.full(len(values),x),values,color="black",s=15,zorder=3)
            ax.set(title=title,xticks=stage_x,xticklabels=("NREM","REM")); ax.grid(alpha=.2,axis="y")
        if key!="test_improvement_over_zero_j_percent": ax.set_yscale("log")
        else: ax.axhline(0,color="black",linewidth=.8)
    axes[0].legend(frameon=False,ncol=2)
    fig.suptitle("H1 predictive performance: four matched models",fontsize=16)
    fig.savefig(output/"01_predictive_performance.png",dpi=220); plt.close(fig)

def plot_learning(histories,output):
    fig,axes=plt.subplots(1,2,figsize=(15,5.5),constrained_layout=True)
    for ax,stage in zip(axes,("NREM","REM"),strict=True):
        for method in METHODS:
            curves=[np.asarray(histories[(method,name)]["val_raw_mse"],float) for name in STAGES[stage]]
            length=max(map(len,curves)); padded=np.full((len(curves),length),np.nan)
            for index,curve in enumerate(curves): padded[index,:len(curve)]=curve
            epoch=np.arange(1,length+1); center=np.nanmedian(padded,axis=0); low=np.nanpercentile(padded,25,axis=0); high=np.nanpercentile(padded,75,axis=0)
            ax.plot(epoch,center,color=COLORS[method],label=LABELS[method]); ax.fill_between(epoch,low,high,color=COLORS[method],alpha=.14)
        ax.set(title=stage,xlabel="Epoch",ylabel="Validation raw MSE",yscale="log"); ax.grid(alpha=.2); ax.legend(frameon=False,ncol=2)
    fig.suptitle("Validation learning curves: median and IQR across four intervals",fontsize=16)
    fig.savefig(output/"02_learning_curves.png",dpi=220); plt.close(fig)

def green_rows(source_roots):
    rows=[]
    for method in METHODS:
        for stage,names in STAGES.items():
            for name in names:
                path=source_roots[(method,name)]/"metrics_by_start_seed.csv"
                with path.open(newline="",encoding="utf-8") as stream: values=[row for row in csv.DictReader(stream) if row["method"]=="time_varying"]
                rows.append({"method":LABELS[method],"stage":stage,"interval":name,
                    **{key:float(np.median([float(row[key]) for row in values])) for key in ("total_energy","spread","n_eff")}})
    return rows

def plot_green_summary(rows,output):
    fig,axes=plt.subplots(1,3,figsize=(17,5.5),constrained_layout=True); specs=(("total_energy","Median total response energy",True),("spread","Median off-diagonal spread",True),("n_eff","Median effective channel count",False)); width=.18
    for ax,(key,title,log) in zip(axes,specs,strict=True):
        for index,method in enumerate(METHODS):
            for stage_index,stage in enumerate(("NREM","REM")):
                values=np.asarray([r[key] for r in rows if r["method"]==LABELS[method] and r["stage"]==stage]); x=stage_index+(index-1.5)*width
                ax.bar(x,np.median(values),width,color=COLORS[method],alpha=.82,label=LABELS[method] if stage_index==0 else None); ax.scatter(np.full(4,x),values,color="black",s=15,zorder=3)
        ax.set(title=title,xticks=(0,1),xticklabels=("NREM","REM")); ax.grid(alpha=.2,axis="y")
        if log: ax.set_yscale("log")
    axes[0].legend(frameon=False,ncol=2); fig.suptitle("H1 Green-response metrics across independent intervals",fontsize=16)
    fig.savefig(output/"03_green_metric_comparison.png",dpi=220); plt.close(fig)

def main()->int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-green-root",type=Path,default=Path(r"C:/Users/egoni/Applied-mathematics/analysis/ecog_green_subset_8_clip01"))
    parser.add_argument("--legacy-subset-archive",type=Path,default=Path(r"C:/Users/egoni/Applied-mathematics/analysis/ecog-subset-7-individual/ecog-subset-9-c8167ee.tar.gz"))
    parser.add_argument("--legacy-rem18-archive",type=Path,default=Path(r"C:/Users/egoni/Applied-mathematics/analysis/ecog-rem18-clip-1e-1/ecog-rem18-clip-1e-1.tar.gz"))
    parser.add_argument("--sg-root",type=Path,default=ROOT/"analysis/h1_green_rollout_16")
    parser.add_argument("--sg-green-root",type=Path,default=ROOT/"analysis/h1_green_rollout_h1_figures_subset8/interval_green")
    parser.add_argument("--g-root",type=Path,default=ROOT/"analysis/ecog_gjode_matched_c4bd465_recovery/ecog-gjode-matched-c4bd465/H1")
    parser.add_argument("--g-green-root",type=Path,default=ROOT/"analysis/h1_gjode_green_subset8/interval_green")
    parser.add_argument("--source-root",type=Path,default=ROOT/"analysis/h1_green_rollout_h1_figures_subset8/source_snapshot")
    parser.add_argument("--output-root",type=Path,default=ROOT/"analysis/final_hypothesis1_h1_four_methods")
    parser.add_argument("--resume",action="store_true",help="Reuse an incomplete output directory; completed summary files are overwritten.")
    args=parser.parse_args(); output=args.output_root.resolve()
    if output.exists() and any(output.iterdir()) and not args.resume: raise FileExistsError(f"Output must be new or empty: {output}")
    output.mkdir(parents=True,exist_ok=True)
    legacy=LegacyTraining(args.legacy_subset_archive.resolve(),args.legacy_rem18_archive.resolve()); performance=[]; histories={}
    try:
        for stage,names in STAGES.items():
            for name in names:
                for method in METHODS:
                    if method in ("jode","sode"):
                        arm=method; metrics=legacy.json(name,arm,"metrics.json"); history=legacy.history(name,arm)
                    else:
                        root=direct_training_root(method,name,args.sg_root.resolve(),args.g_root.resolve()); metrics=read_json(root/"metrics.json"); history=np.genfromtxt(root/"history.csv",delimiter=",",names=True)
                    performance.append({"method":LABELS[method],"stage":stage,"interval":name,"epochs":metrics["epochs_completed"],"training_seconds":metrics["training_seconds"],"val_raw_mse":metrics["val_raw_mse"],"test_raw_mse":metrics["test_raw_mse"],"test_scaled_mse":metrics["test_scaled_mse"],"test_improvement_over_zero_j_percent":100*metrics["test_improvement_over_zero_j_fraction"]})
                    histories[(method,name)]=history
    finally: legacy.close()
    write_rows(output/"predictive_performance.csv",performance); plot_performance(performance,output); plot_learning(histories,output)
    sources={}
    for stage,names in STAGES.items():
        for name in names:
            sources[("jode",name)]=args.legacy_green_root.resolve()/name/"jode"
            sources[("sode",name)]=args.legacy_green_root.resolve()/name/"sjode"
            sources[("sgjode",name)]=args.sg_green_root.resolve()/name/"green_rollout"
            sources[("gjode",name)]=args.g_green_root.resolve()/name/"gjode"
    for path in sources.values():
        if not (path/"energy_matrix.csv").is_file(): raise FileNotFoundError(path)
    grows=green_rows(sources); write_rows(output/"green_interval_summary.csv",grows); plot_green_summary(grows,output)
    stage_rows=[]
    for method in METHODS:
        for stage in STAGES:
            chosen=[r for r in grows if r["method"]==LABELS[method] and r["stage"]==stage]
            stage_rows.append({"method":LABELS[method],"stage":stage,**{key:float(np.median([r[key] for r in chosen])) for key in ("total_energy","spread","n_eff")}})
    write_rows(output/"green_stage_summary.csv",stage_rows)
    with tempfile.TemporaryDirectory(prefix="h1-four-green-") as temporary:
        unified=Path(temporary)/"green"; unified.mkdir()
        for names in STAGES.values():
            for name in names:
                target=unified/name; target.mkdir()
                for method in METHODS: copy_green_inputs(sources[(method,name)],target/method)
        stage=load_module(args.source_root.resolve()/"RUN_ECOG_GREEN_STAGE_COMPARISON.py","h1_four_stage"); stage.ARMS=METHODS; stage.EXPECTED=STAGES
        invoke(stage,["--input-root",str(unified),"--output-root",str(output/"stage_comparison")])
        circos=load_module(args.source_root.resolve()/"RUN_ECOG_GREEN_CIRCOS.py","h1_four_circos"); circos.ARMS=METHODS; circos.STAGE_INTERVALS=STAGES
        invoke(circos,["--input-root",str(unified),"--output-root",str(output/"circos_v07"),"--max-links","50","--min-abs-link-quantile","0.0","--arm","both"])
    means={(method,stage):np.mean([r["test_raw_mse"] for r in performance if r["method"]==LABELS[method] and r["stage"]==stage]) for method in METHODS for stage in STAGES}
    lines=["# Hypothesis 1: four-method NREM/REM comparison","","Methods: JODE, output-scaled sJODE, output-scaled Green rollout (sgJODE), and unscaled Green rollout (gJODE). All entries use the same four NREM and four REM intervals and seed 42.","","| Method | NREM mean test raw MSE | REM mean test raw MSE |","|---|---:|---:|"]
    lines += [f"| {LABELS[m]} | {means[(m,'NREM')]:.3f} | {means[(m,'REM')]:.3f} |" for m in METHODS]
    lines += ["","Green responses use a 0.2-s horizon, 0.1-s start stride, unit channel perturbation, midpoint matrix exponential integration, and interval-median aggregation. Circos differences are NREM minus REM. With four intervals per state, results are descriptive and not a well-powered significance test."]
    (output/"README.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(f"H1 four-method final suite: {output}"); return 0

if __name__=="__main__": raise SystemExit(main())
