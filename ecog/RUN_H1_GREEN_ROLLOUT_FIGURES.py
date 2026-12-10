"""Reproduce the H1 subset-8 figure suite for the Green-rollout arm only."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
EXPECTED={
    "REM":("REM_interval01","REM_interval02","REM_interval03","REM_interval18"),
    "NREM":("NREM_interval01","NREM_interval02","NREM_interval03","NREM_interval04"),
}

def sha256(path:Path)->str:
    digest=hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""): digest.update(chunk)
    return digest.hexdigest()

def load_module(path:Path,name:str):
    spec=importlib.util.spec_from_file_location(name,path)
    if spec is None or spec.loader is None: raise ImportError(path)
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module); return module

def invoke_main(module,arguments:list[str])->None:
    previous=sys.argv
    try:
        sys.argv=[str(Path(module.__file__).name),*arguments]
        result=module.main()
        if result not in (None,0): raise RuntimeError(f"{module.__file__} returned {result}")
    finally: sys.argv=previous

def validate_training_root(path:Path,stage:str,interval:int)->None:
    config=json.loads((path/"config.json").read_text(encoding="utf-8"))
    if config["data"]["selection"]!={"stage":stage,"intervals":[interval]}: raise ValueError(f"Selection mismatch: {path}")
    arm=path/"seed-42/green_rollout"
    status=json.loads((arm/"status.json").read_text(encoding="utf-8"))
    if status["status"]!="complete": raise ValueError(f"Incomplete training: {path}")
    for name in ("dynamics.npz","dynamics_metadata.json"):
        if not (arm/name).is_file(): raise FileNotFoundError(arm/name)

def main()->int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-root",type=Path,default=ROOT/"analysis/h1_green_rollout_16/h1-green-16-f1aa69e")
    parser.add_argument("--rem18-root",type=Path,default=ROOT/"analysis/h1_green_rollout_16/h1-green-rem18-d6349d4")
    parser.add_argument("--legacy-script-root",type=Path,default=Path(r"C:/Users/egoni/Applied-mathematics"))
    parser.add_argument("--output-root",type=Path,default=ROOT/"analysis/h1_green_rollout_h1_figures_subset8")
    args=parser.parse_args(); output=args.output_root.resolve()
    if output.exists() and any(output.iterdir()): raise FileExistsError(f"Output must be new or empty: {output}")
    output.mkdir(parents=True,exist_ok=True); interval_output=output/"interval_green"; interval_output.mkdir()
    config_output=output/"configs"; config_output.mkdir(); source_output=output/"source_snapshot"; source_output.mkdir()

    legacy={
        "stage":args.legacy_script_root.resolve()/"RUN_ECOG_GREEN_STAGE_COMPARISON.py",
        "circos_v07":args.legacy_script_root.resolve()/"RUN_ECOG_GREEN_CIRCOS.py",
    }
    for path in legacy.values():
        if not path.is_file(): raise FileNotFoundError(path)
        shutil.copy2(path,source_output/path.name)

    base=json.loads((ROOT/"code/experiments/exp_ecog_green/configs/rem_interval18.json").read_text(encoding="utf-8"))
    interval_manifest=[]
    for stage,names in EXPECTED.items():
        for name in names:
            interval=int(name[-2:]); training=(args.rem18_root if name=="REM_interval18" else args.training_root/name).resolve()
            validate_training_root(training,stage,interval)
            destination=interval_output/name
            config=json.loads(json.dumps(base)); config["input"]["interval_root"]=str(training); config["input"]["arms"]={"green_rollout":"seed-42/green_rollout"}; config["output_root"]=str(destination)
            config_path=config_output/f"{name}.json"; config_path.write_text(json.dumps(config,indent=2)+"\n",encoding="utf-8")
            command=[sys.executable,"-u",str(ROOT/"RUN_ECOG_GREEN.py"),"--config",str(config_path),"--output",str(destination)]
            subprocess.run(command,cwd=ROOT,check=True)
            interval_manifest.append({"stage":stage,"interval":interval,"label":name,"training_root":str(training),"green_output":str(destination),"training_dynamics_sha256":sha256(training/"seed-42/green_rollout/dynamics.npz")})

    stage_output=output/"stage_comparison"
    stage_module=load_module(legacy["stage"],"legacy_h1_stage_comparison")
    stage_module.ARMS=("green_rollout",)
    stage_module.EXPECTED=EXPECTED
    invoke_main(stage_module,["--input-root",str(interval_output),"--output-root",str(stage_output)])

    circos_output=output/"circos_v07"
    circos_module=load_module(legacy["circos_v07"],"legacy_h1_circos_v07")
    circos_module.ARMS=("green_rollout",)
    circos_module.STAGE_INTERVALS=EXPECTED
    invoke_main(circos_module,["--input-root",str(interval_output),"--output-root",str(circos_output),"--max-links","50","--min-abs-link-quantile","0.0","--arm","green_rollout"])

    manifest={
        "model":"green_rollout","intervals":EXPECTED,"independent_unit":"interval","stage_aggregation":"median across four intervals",
        "difference_convention":{"stage_comparison":"REM minus NREM","circos_v07":"NREM minus REM"},
        "legacy_source_sha256":{key:sha256(path) for key,path in legacy.items()},"interval_runs":interval_manifest,
    }
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    print(f"Green-rollout H1 figure suite: {output}")
    return 0

if __name__=="__main__": raise SystemExit(main())
