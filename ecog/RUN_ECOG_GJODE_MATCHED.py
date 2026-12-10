"""Run unscaled Green-rollout JacobianODE (gJODE) on matched ECoG data.

The runner intentionally reuses the exact IOI and H1 preprocessing, split,
normalization, model, optimizer, and numerical settings used by the completed
JODE/sJODE/gsJODE experiments.  Only two choices differ from gsJODE:

* the public arm is ``gjode``;
* the Jacobian head uses scaling mode ``none``.

Jobs in the main phase:
  1. one pooled IOI panel containing all 18 two-second intervals;
  2. H1 NREM intervals 01--04;
  3. H1 REM intervals 01--03 and 18.

The preflight phase performs one compiled forward/backward/update check for a
representative IOI split and a representative H1 split.  No full training is
started by preflight.  A failed job stops the batch immediately.
"""
import argparse
import copy
import json
import os
import subprocess
import sys
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parent
CONFIG_ROOT=ROOT/"code/experiments/exp_ecog_jode/configs"
IOI_CONFIG=CONFIG_ROOT/"ioi_panel.json"
IOI_PREFLIGHT_CONFIG=CONFIG_ROOT/"ioi_interval01_diagnostic.json"
H1_TEMPLATE=CONFIG_ROOT/"h1_green_interval_template.json"
H1_TARGETS=(("NREM",1),("NREM",2),("NREM",3),("NREM",4),
            ("REM",1),("REM",2),("REM",3),("REM",18))

def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+".tmp")
    temporary.write_text(json.dumps(value,indent=2)+"\n",encoding="utf-8")
    temporary.replace(path)

def load(path):
    return json.loads(path.read_text(encoding="utf-8"))

def source_commit():
    explicit=os.environ.get("ECOG_SOURCE_COMMIT")
    if explicit: return explicit
    result=subprocess.run(
        ["git","-C",str(ROOT),"rev-parse","HEAD"],
        capture_output=True,text=True,check=True)
    return result.stdout.strip()

def matched_config(base,input_root,selection=None):
    cfg=copy.deepcopy(base)
    cfg["data"]["input_root"]=str(input_root.resolve())
    if selection is not None: cfg["data"]["selection"]=selection
    return cfg

def make_jobs(output,input_ioi,input_h1,phase):
    jobs=[]
    if phase=="preflight":
        ioi=matched_config(load(IOI_PREFLIGHT_CONFIG),input_ioi)
        h1=matched_config(load(H1_TEMPLATE),input_h1,{"stage":"REM","intervals":[18]})
        for name,cfg in (("IOI_interval01_preflight",ioi),("REM_interval18_preflight",h1)):
            config_path=output/"configs"/(name+".json"); dump(config_path,cfg)
            jobs.append((name,config_path,output/"preflight"/name,"check"))
        return jobs

    ioi=matched_config(load(IOI_CONFIG),input_ioi)
    config_path=output/"configs"/"IOI_panel.json"; dump(config_path,ioi)
    command="inspect" if phase=="inspect" else "train"
    jobs.append(("IOI_panel",config_path,output/"IOI_panel",command))
    base=load(H1_TEMPLATE)
    for stage,interval in H1_TARGETS:
        name=f"{stage}_interval{interval:02d}"
        cfg=matched_config(base,input_h1,{"stage":stage,"intervals":[interval]})
        config_path=output/"configs"/(name+".json"); dump(config_path,cfg)
        jobs.append((name,config_path,output/"H1"/name,command))
    return jobs

def complete(job_root,command):
    status=job_root/"seed-42/gjode/status.json"
    artifact=job_root/"seed-42/gjode"/("check.json" if command=="check" else "metrics.json")
    return status.is_file() and artifact.is_file() and load(status).get("status")=="complete"

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("inspect","preflight","train"))
    parser.add_argument("--output-root",type=Path,required=True)
    parser.add_argument("--ioi-input",type=Path,default=ROOT/"data/IOI_2s_Panel_seed20261129")
    parser.add_argument("--h1-input",type=Path,default=ROOT/"data/H1_4s_Epochs_20261128_153821")
    parser.add_argument("--python",type=Path,default=Path(sys.executable))
    parser.add_argument("--device",choices=("cpu","gpu"),default="gpu")
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    output=args.output_root.resolve(); output.mkdir(parents=True,exist_ok=True)
    commit=source_commit(); jobs=make_jobs(output,args.ioi_input,args.h1_input,args.phase)
    records=[]
    for name,config_path,job_root,command in jobs:
        if command!="inspect" and args.resume and complete(job_root,command):
            records.append({"job":name,"command":command,"status":"already_complete"})
            dump(output/f"{args.phase}_status.json",{"source_commit":commit,"arm":"gjode","jobs":records})
            continue
        cmd=[str(args.python),"-u",str(ROOT/"RUN_ECOG_JODE.py"),command,
             "--config",str(config_path),"--device",args.device,"--arm","gjode"]
        if command!="inspect":
            cmd.extend(("--output",str(job_root)))
            if job_root.exists(): cmd.append("--resume")
        started=datetime.now(timezone.utc).isoformat()
        result=subprocess.run(cmd,cwd=ROOT,env={**os.environ,"ECOG_SOURCE_COMMIT":commit},check=False)
        records.append({"job":name,"command":command,
                        "status":"complete" if result.returncode==0 else "failed",
                        "returncode":result.returncode,"started_utc":started,
                        "finished_utc":datetime.now(timezone.utc).isoformat()})
        dump(output/f"{args.phase}_status.json",{"source_commit":commit,"arm":"gjode","jobs":records})
        if result.returncode!=0: return result.returncode
    return 0

if __name__=="__main__": raise SystemExit(main())
