"""Build the final IOI JODE/sJODE/sgJODE/gJODE comparison suite."""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import shutil
import sys
import tempfile

ROOT=Path(__file__).resolve().parent

def load_module(path:Path):
    spec=importlib.util.spec_from_file_location("ioi_multi_method",path)
    if spec is None or spec.loader is None: raise ImportError(path)
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module); return module

def copy_training_tree(source:Path,destination:Path)->None:
    """Copy training artifacts into the temporary unified four-arm layout."""
    shutil.copytree(source,destination)

def main()->int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--three-method-root",type=Path,default=ROOT/"analysis/ioi_green_rollout/ioi-panel-main-404144a")
    parser.add_argument("--gjode-root",type=Path,default=ROOT/"analysis/ecog_gjode_matched_c4bd465_recovery/ecog-gjode-matched-c4bd465/IOI_panel")
    parser.add_argument("--output-root",type=Path,default=ROOT/"analysis/final_hypothesis2_ioi_four_methods")
    args=parser.parse_args(); old=args.three_method_root.resolve(); gjode=args.gjode_root.resolve(); output=args.output_root.resolve()
    if output.exists() and any(output.iterdir()): raise FileExistsError(f"Output must be new or empty: {output}")
    for root in (old,gjode):
        if not (root/"dataset_summary.json").is_file(): raise FileNotFoundError(root/"dataset_summary.json")

    module=load_module(ROOT/"RUN_IOI_THREE_METHOD_FIGURES.py")
    module.ARMS=("jode","sode","green_rollout","gjode")
    module.LABELS={"jode":"JODE","sode":"sJODE","green_rollout":"sgJODE","gjode":"gJODE"}
    module.COLORS={"jode":"#3366AA","sode":"#E68613","green_rollout":"#2A9D8F","gjode":"#C44E52"}

    with tempfile.TemporaryDirectory(prefix="ioi-four-method-") as temporary:
        combined=Path(temporary)/"training"
        combined.mkdir(); (combined/"seed-42").mkdir()
        for name in ("config.json","dataset_summary.json","input_sha256.json","source_revision.json","training_channel_range.npy","train_only_normalization.npz","zero_j_baseline.json"):
            source=old/name
            if source.is_file(): shutil.copy2(source,combined/name)
        for arm in ("jode","sode","green_rollout"):
            copy_training_tree(old/"seed-42"/arm,combined/"seed-42"/arm)
        copy_training_tree(gjode/"seed-42/gjode",combined/"seed-42/gjode")
        previous=sys.argv
        try:
            sys.argv=["RUN_IOI_THREE_METHOD_FIGURES.py","--input-root",str(combined),"--output-root",str(output)]
            result=module.main()
            if result not in (None,0): raise RuntimeError(f"Comparison runner returned {result}")
        finally: sys.argv=previous
    return 0

if __name__=="__main__": raise SystemExit(main())
