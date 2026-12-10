"""Compute H1 Green responses and v07 circos figures for unscaled gJODE."""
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

def main()->int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-root",type=Path,default=ROOT/"analysis/ecog_gjode_matched_c4bd465_recovery/ecog-gjode-matched-c4bd465/H1")
    parser.add_argument("--output-root",type=Path,default=ROOT/"analysis/h1_gjode_green_subset8")
    parser.add_argument("--legacy-source-root",type=Path,default=ROOT/"analysis/h1_green_rollout_h1_figures_subset8/source_snapshot")
    args=parser.parse_args(); training_root=args.training_root.resolve(); output=args.output_root.resolve()
    if output.exists() and any(output.iterdir()): raise FileExistsError(f"Output must be new or empty: {output}")
    output.mkdir(parents=True,exist_ok=True); interval_output=output/"interval_green"; interval_output.mkdir()
    config_output=output/"configs"; config_output.mkdir(); source_output=output/"source_snapshot"; source_output.mkdir()
    legacy={"stage":args.legacy_source_root.resolve()/"RUN_ECOG_GREEN_STAGE_COMPARISON.py","circos_v07":args.legacy_source_root.resolve()/"RUN_ECOG_GREEN_CIRCOS.py"}
    for path in legacy.values():
        if not path.is_file(): raise FileNotFoundError(path)
        shutil.copy2(path,source_output/path.name)
    base=json.loads((ROOT/"code/experiments/exp_ecog_green/configs/rem_interval18.json").read_text(encoding="utf-8"))
    manifest=[]
    for stage,names in EXPECTED.items():
        for name in names:
            interval=int(name[-2:]); training=training_root/name; arm=training/"seed-42/gjode"
            status=json.loads((arm/"status.json").read_text(encoding="utf-8"))
            metrics=json.loads((arm/"metrics.json").read_text(encoding="utf-8"))
            if status.get("status")!="complete" or metrics.get("jacobian_scaling_mode")!="none": raise ValueError(f"Invalid gJODE training: {training}")
            destination=interval_output/name
            config=json.loads(json.dumps(base)); config["input"]["interval_root"]=str(training); config["input"]["arms"]={"gjode":"seed-42/gjode"}; config["output_root"]=str(destination)
            config_path=config_output/f"{name}.json"; config_path.write_text(json.dumps(config,indent=2)+"\n",encoding="utf-8")
            subprocess.run([sys.executable,"-u",str(ROOT/"RUN_ECOG_GREEN.py"),"--config",str(config_path),"--output",str(destination)],cwd=ROOT,check=True)
            manifest.append({"stage":stage,"interval":interval,"training_root":str(training),"green_output":str(destination),"dynamics_sha256":sha256(arm/"dynamics.npz")})
    stage_module=load_module(legacy["stage"],"h1_gjode_stage"); stage_module.ARMS=("gjode",); stage_module.EXPECTED=EXPECTED
    invoke_main(stage_module,["--input-root",str(interval_output),"--output-root",str(output/"stage_comparison")])
    circos_module=load_module(legacy["circos_v07"],"h1_gjode_circos"); circos_module.ARMS=("gjode",); circos_module.STAGE_INTERVALS=EXPECTED
    invoke_main(circos_module,["--input-root",str(interval_output),"--output-root",str(output/"circos_v07"),"--max-links","50","--min-abs-link-quantile","0.0","--arm","gjode"])
    record={"model":"gJODE","arm":"gjode","jacobian_scaling_mode":"none","intervals":EXPECTED,"independent_unit":"interval","stage_aggregation":"median across four intervals","green":{"horizon_seconds":0.2,"start_stride_seconds":0.1,"integrator":"expm_midpoint","perturbation_amplitude":1.0},"runs":manifest}
    (output/"manifest.json").write_text(json.dumps(record,indent=2)+"\n",encoding="utf-8")
    print(f"H1 gJODE Green suite: {output}")
    return 0

if __name__=="__main__": raise SystemExit(main())
