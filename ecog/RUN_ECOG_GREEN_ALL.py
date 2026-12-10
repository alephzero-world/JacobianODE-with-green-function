"""Run local CPU Green analysis for every downloaded ECoG interval."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
DEFAULT_CONFIG=ROOT/"code"/"experiments"/"exp_ecog_green"/"configs"/"rem_interval18.json"


def complete(path):
    return all((path/arm/"summary.json").exists() and (path/arm/"green_results.npz").exists() for arm in ("jode","sjode"))


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--input-root",type=Path,default=ROOT/"analysis"/"ecog_intervals"); parser.add_argument("--output-root",type=Path,default=ROOT/"analysis"/"ecog_green_all"); parser.add_argument("--config",type=Path,default=DEFAULT_CONFIG); parser.add_argument("--only",action="append",default=[],help="Optional names such as REM_interval18"); parser.add_argument("--dry-run",action="store_true"); args=parser.parse_args()
    input_root=args.input_root.resolve(); output_root=args.output_root.resolve(); base=json.loads(args.config.resolve().read_text(encoding="utf-8"))
    intervals=sorted(path for path in input_root.iterdir() if path.is_dir() and (path.name.startswith("REM_interval") or path.name.startswith("NREM_interval")))
    if args.only: intervals=[path for path in intervals if path.name in set(args.only)]
    if not intervals: raise ValueError(f"No interval directories found below {input_root}")
    print(json.dumps({"count":len(intervals),"intervals":[p.name for p in intervals]},indent=2))
    if args.dry_run: return
    config_root=output_root/"_configs"; config_root.mkdir(parents=True,exist_ok=True)
    for index,interval in enumerate(intervals,1):
        destination=output_root/interval.name; print(f"[{index}/{len(intervals)}] {interval.name}",flush=True)
        if complete(destination): print("  complete; skipping",flush=True); continue
        if destination.exists(): raise FileExistsError(f"Incomplete output exists; inspect or move it before retry: {destination}")
        cfg=json.loads(json.dumps(base)); cfg["input"]["interval_root"]=str(interval); cfg["output_root"]=str(destination)
        config_path=config_root/f"{interval.name}.json"; config_path.write_text(json.dumps(cfg,indent=2)+"\n",encoding="utf-8")
        command=[sys.executable,"-u",str(ROOT/"RUN_ECOG_GREEN.py"),"--config",str(config_path),"--output",str(destination)]
        subprocess.run(command,cwd=ROOT,check=True)
    print(f"All Green analyses: {output_root}")


if __name__=="__main__": main()
