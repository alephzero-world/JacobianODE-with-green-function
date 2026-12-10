"""Train Green rollout independently on H1 NREM01-08 and REM01-08."""
import argparse,json,os,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parent
TEMPLATE=ROOT/"code/experiments/exp_ecog_jode/configs/h1_green_interval_template.json"

def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+".tmp")
    temporary.write_text(json.dumps(value,indent=2)+"\n",encoding="utf-8")
    temporary.replace(path)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output-root",type=Path,required=True)
    parser.add_argument("--input-root",type=Path,default=ROOT/"data/H1_4s_Epochs_20261128_153821")
    parser.add_argument("--python",type=Path,default=Path(sys.executable))
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args(); output=args.output_root.resolve(); output.mkdir(parents=True,exist_ok=True)
    base=json.loads(TEMPLATE.read_text(encoding="utf-8")); source=os.environ.get("ECOG_SOURCE_COMMIT")
    jobs=[]
    for stage in ("NREM","REM"):
        for interval in range(1,9):
            name=f"{stage}_interval{interval:02d}"; job_root=output/name
            cfg=json.loads(json.dumps(base)); cfg["data"]["input_root"]=str(args.input_root.resolve())
            cfg["data"]["selection"]={"stage":stage,"intervals":[interval]}
            config_path=output/"configs"/f"{name}.json"; dump(config_path,cfg)
            status=job_root/"seed-42/green_rollout/status.json"
            if args.resume and status.exists() and json.loads(status.read_text(encoding="utf-8")).get("status")=="complete":
                jobs.append({"job":name,"status":"already_complete"}); dump(output/"batch_status.json",{"source_commit":source,"jobs":jobs}); continue
            command=[str(args.python),"-u",str(ROOT/"RUN_ECOG_JODE.py"),"train","--config",str(config_path),"--device","gpu","--arm","green_rollout","--output",str(job_root)]
            if job_root.exists(): command.append("--resume")
            started=datetime.now(timezone.utc).isoformat(); result=subprocess.run(command,cwd=ROOT,env=os.environ.copy(),check=False)
            jobs.append({"job":name,"status":"complete" if result.returncode==0 else "failed","returncode":result.returncode,"started_utc":started,"finished_utc":datetime.now(timezone.utc).isoformat()})
            dump(output/"batch_status.json",{"source_commit":source,"jobs":jobs})
            if result.returncode!=0: return result.returncode
    return 0

if __name__=="__main__": raise SystemExit(main())
