"""Recompute 1–200-step Green errors and verify common trajectory data."""
from pathlib import Path
import csv
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import expm


OUT = Path(__file__).resolve().parent
BENCH = OUT.parent
FHN = BENCH.parent / "fhn_seed42_four_models/runs"
L96 = BENCH / "lorenz96_standard"
FHN_DATA = BENCH.parent / "fhn_seed42_four_models/code/experiments/exp05_fhn/datasets/paper_sampling"
L96_DATA = L96 / "dataset/lorenz96.npz"
STEPS = 200
SUBSTEPS = 32
STARTS = (100, 500, 900)
MODELS = ("JODE", "sJODE", "gJODE", "SPIN", "TS-JODE")
COLORS = {"JODE":"#2166ac", "sJODE":"#e08214", "gJODE":"#1b9e77",
          "SPIN":"#b2182b", "TS-JODE":"#762a83"}
SCENARIOS = (
    ("fhn00", "FHN 0%", FHN_DATA / "fhn_noise_00.npz", 2, 0.021333333333333333, {
        **{k:FHN / "noise00" / k for k in MODELS[:4]},
        "TS-JODE":BENCH / "fhn00_ts_jode/runs/TS-JODE"}),
    ("fhn05", "FHN 5%", FHN_DATA / "fhn_noise_05.npz", 2, 0.021333333333333333, {
        **{k:FHN / "noise05" / k for k in MODELS[:4]},
        "TS-JODE":BENCH / "fhn05_ts_jode/runs/TS-JODE"}),
    ("lorenz96", "Lorenz-96", L96_DATA, 12, 0.017952179880842408, {
        "JODE":L96 / "runs/JODE",
        "sJODE":L96 / "runs/sJODE",
        "gJODE":L96 / "runs/gJODE",
        "SPIN":L96 / "runs/SPIN",
        "TS-JODE":L96 / "runs/TS-JODE"}),
)


def paths(jacobians, n, length, dim):
    full = jacobians.reshape(n, length, dim, dim)
    return np.stack([full[i, start:start + STEPS + 1] for i in range(n) for start in STARTS])


def propagate(jacobians, dt):
    count, length, dim, _ = jacobians.shape
    matrix = np.broadcast_to(np.eye(dim), (count, dim, dim)).copy()
    result = np.empty((length - 1, count, dim, dim))
    for t in range(length - 1):
        for k in range(SUBSTEPS):
            alpha = (k + .5) / SUBSTEPS
            jacobian = (1 - alpha) * jacobians[:, t] + alpha * jacobians[:, t + 1]
            matrix = expm(jacobian * (dt / SUBSTEPS)) @ matrix
        result[t] = matrix
    return result


def main():
    csv_rows = []
    audit = {}
    for code, title, dataset, dim, dt, folders in SCENARIOS:
        file_hash = hashlib.sha256(dataset.read_bytes()).hexdigest()
        with np.load(dataset, allow_pickle=False) as d:
            times = d["times"].copy()
            ids = {key:d[f"{key}_ids"].copy() for key in ("train", "val", "test")}
            clean = d["clean_values"].copy() if "clean_values" in d else d["values"].copy()
        assert np.isclose(times[1]-times[0], dt)
        assert [len(ids[k]) for k in ("train","val","test")] == [26,6,8]
        np.testing.assert_array_equal(np.sort(np.concatenate(list(ids.values()))), np.arange(len(clean)))
        test = clean[ids["test"]]
        reference_arrays = None
        ref_green = None
        audit[code] = {"dataset_sha256":file_hash,"split_ids":{k:v.tolist() for k,v in ids.items()},
                       "time_step":dt,"models":{}}
        fig, ax = plt.subplots(figsize=(10.2, 6), constrained_layout=True)
        for model, folder in folders.items():
            config = json.loads((folder / "config.json").read_text(encoding="utf8"))
            if config["data_sha256"] != file_hash:
                raise ValueError(f"{code}/{model}: not common bench, dataset hash mismatch")
            with np.load(folder / "predictions.npz", allow_pickle=False) as z:
                required = ("jacobian_states","jacobian_true","jacobian_pred","windows_true","rollout_true")
                arrays = {k:z[k].copy() for k in required}
            np.testing.assert_array_equal(arrays["jacobian_states"], test.reshape(-1, dim))
            if reference_arrays is None:
                reference_arrays = arrays
                true_paths = paths(arrays["jacobian_true"], len(test), len(times), dim)
                ref_green = propagate(true_paths, dt)
            else:
                for k in ("jacobian_states", "jacobian_true", "windows_true", "rollout_true"):
                    np.testing.assert_array_equal(arrays[k], reference_arrays[k])
            pred_paths = paths(arrays["jacobian_pred"], len(test), len(times), dim)
            pred_green = propagate(pred_paths, dt)
            denominator = np.linalg.norm(ref_green.reshape(STEPS, -1), axis=1)
            errors = 100 * np.linalg.norm((pred_green-ref_green).reshape(STEPS,-1),axis=1) / denominator
            if not np.isfinite(errors).all():
                raise ValueError(f"{code}/{model}: nonfinite Green relative error")
            label = "SPIN Stage 1" if model == "SPIN" else model
            ax.plot(np.arange(1,STEPS+1), errors, color=COLORS[model], label=label, linewidth=1.8)
            csv_rows.extend({"benchmark":title,"model":model,"step":i,"relative_error_percent":float(x)}
                            for i,x in enumerate(errors,1))
            audit[code]["models"][model] = {"recorded_data_sha256":config["data_sha256"],
                "test_states_windows_jacobian_match":True,
                "initialization":config.get("jacobian_initialization",
                    "match-physical" if model=="TS-JODE" else "original run")}
            print(code, model, {h:round(float(errors[h-1]),4) for h in (1,5,10,20,50,100,200)}, flush=True)
        ax.axhline(100,color="#555555",linestyle="--",linewidth=1,label="relative error = 100%")
        ax.set_yscale("log")
        ax.set_xlim(1,STEPS)
        ax.set_xticks((1,10,50,100,150,200))
        ax.set_xlabel("Horizon (steps)")
        ax.set_ylabel("Green relative error (%)")
        ax.set_title(title)
        ax.grid(True,which="both",alpha=.25)
        ax.legend(ncol=2)
        for ext in ("png","svg"):
            fig.savefig(OUT / f"green_{code}.{ext}",dpi=200,bbox_inches="tight")
        plt.close(fig)
    with (OUT / "green_all_steps.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=("benchmark","model","step","relative_error_percent"))
        writer.writeheader()
        writer.writerows(csv_rows)
    (OUT / "dataset_audit.json").write_text(json.dumps(audit,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
    print("Complete",len(csv_rows),"model-step values",flush=True)


if __name__ == "__main__":
    main()

