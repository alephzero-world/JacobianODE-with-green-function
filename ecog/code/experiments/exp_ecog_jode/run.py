"""Preprocess exported H1 MAT files; train/evaluate paired JODE and sODE."""
import argparse,csv,hashlib,json,os,platform,subprocess,sys,time,traceback
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from .data import build_dataset,channel_range,discover
from .core import ARMS,GREEN_ARMS,green_predictor,initialize,matrix,predictor,prepare

def dump(path,value):
    temporary=path.with_name(path.name+".tmp")
    temporary.write_text(json.dumps(value,indent=2)+"\n",encoding="utf-8")
    temporary.replace(path)
def save_params(path,params):
    named={}
    for i,layer in enumerate(params): named[f"weight_{i}"]=np.asarray(layer["w"]); named[f"bias_{i}"]=np.asarray(layer["b"])
    temporary=path.with_name(path.name+".tmp.npz")
    np.savez(temporary,**named); temporary.replace(path)

def save_history(path,history):
    temporary=path.with_name(path.name+".tmp")
    with temporary.open("w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f); writer.writerow(("epoch","step","train_loss","train_trajectory_loss","train_loop_loss","val_raw_mse","bad_checks","seconds")); writer.writerows(history)
    temporary.replace(path)

def source_revision():
    root=Path(__file__).resolve().parents[3]
    explicit=os.environ.get("ECOG_SOURCE_COMMIT")
    if explicit: return {"commit":explicit,"source":"ECOG_SOURCE_COMMIT"}
    try:
        commit=subprocess.run(["git","-C",str(root),"rev-parse","HEAD"],capture_output=True,text=True,check=True).stdout.strip()
        return {"commit":commit,"source":"git"}
    except (FileNotFoundError,subprocess.CalledProcessError):
        marker=root/"SOURCE_COMMIT"
        return {"commit":marker.read_text(encoding="utf-8").strip() if marker.exists() else None,"source":"SOURCE_COMMIT" if marker.exists() else "unavailable"}

def input_hashes(dataset):
    paths=sorted({Path(item["file"]) for split in dataset["metadata"].values() for item in split})
    result={}
    for path in paths:
        digest=hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda:stream.read(1024*1024),b""): digest.update(chunk)
        result[str(path)]=digest.hexdigest()
    return result

def environment(device,jax):
    try: gpu=subprocess.run(["nvidia-smi","--query-gpu=name,memory.total,driver_version","--format=csv,noheader"],capture_output=True,text=True,check=False).stdout.strip().splitlines()
    except FileNotFoundError: gpu=[]
    return {"python":sys.version,"platform":platform.platform(),"jax":jax.__version__,"jax_backend":jax.default_backend(),"jax_devices":[str(x) for x in jax.devices()],"requested_device":device,"nvidia_smi":gpu}

def jacobian_to_physical(coordinate_jacobian,coordinate_scale):
    """Convert J_z to J_x for z=diag(scale)^-1 (x-center)."""
    array=np.asarray(coordinate_jacobian); scale=np.asarray(coordinate_scale)
    leading=(1,)*(array.ndim-2)
    return array*scale.reshape(*leading,-1,1)/scale.reshape(*leading,1,-1)

def zero_j_baseline(dataset,scale=None):
    result={"definition":"J(x)=0 with the same per-window anchor velocity used by JODE"}; warmup=dataset["warmup"]; dt=dataset["dt"]
    scale=np.asarray(dataset["normalization"]["physical_channel_range"])
    for split in ("val","test"):
        truth=dataset["physical_windows"][split]; anchor=truth[:,warmup-1]; velocity=(anchor-truth[:,0])/((warmup-1)*dt)
        steps=np.arange(1,truth.shape[1]-warmup+1,dtype=float)*dt
        future=anchor[:,None,:]+steps[None,:,None]*velocity[:,None,:]
        prediction=np.concatenate((truth[:,:warmup],future),axis=1); error=prediction[:,warmup:]-truth[:,warmup:]
        result[split+"_raw_mse"]=float(np.mean(error**2)); result[split+"_scaled_mse"]=float(np.mean((error/scale)**2)); result[split+"_channel_mse"]=np.mean(error**2,axis=(0,1)).tolist()
    return result

def train(dataset,scale,cfg,arm,seed,out,device="gpu",check_only=False):
    if device not in {"cpu","gpu"}: raise ValueError("device must be cpu or gpu")
    # JAX treats the generic "gpu" platform as an alias for every supported
    # GPU backend (currently CUDA and ROCm).  A CUDA-only installation can
    # therefore fail while trying to initialize the unavailable ROCm backend.
    # Select CUDA explicitly while keeping the public CLI device name "gpu".
    os.environ.setdefault("JAX_PLATFORMS",{"cpu":"cpu","gpu":"cuda"}[device])
    import jax; jax.config.update("jax_enable_x64",cfg["model"]["dtype"]=="float64")
    import jax.numpy as jnp; import optax
    if jax.default_backend()!=device: raise RuntimeError(f"Requested {device}, but JAX backend is {jax.default_backend()}")
    out.mkdir(parents=True,exist_ok=True); w=dataset["windows"]; physical_w=dataset["physical_windows"]; warmup=dataset["warmup"]; n=w["train"].shape[-1]
    normalization=dataset["normalization"]; normalized=normalization["enabled"]
    coordinate_center=np.asarray(normalization["center"]); coordinate_scale=np.asarray(normalization["scale"])
    physical_scale=np.asarray(normalization["physical_channel_range"]); loss_scale=np.ones(n) if normalized else physical_scale
    num=cfg["numerics"]; tr=cfg["training"]
    prepared={k:prepare(v,dataset["dt"],warmup,num["anchor_quadrature_points"]) for k,v in w.items()}
    params=initialize(seed,n,tuple(cfg["model"]["hidden_widths"]),jnp); mode=ARMS[arm]
    jac=lambda p,x:matrix(p,x,physical_scale,mode,jax,jnp,normalized)
    green_rollout=arm in GREEN_ARMS; velocity_forecast=None
    if green_rollout:
        if num.get("green_rollout_integrator","rk38")!="rk38": raise ValueError("Only rk38 Green rollout integration is supported")
        predict,increment,vector_field,velocity_predict=green_predictor(
            jac,dataset["dt"],warmup,num["line_quadrature_points"],
            int(num.get("green_rollout_substeps",8)),jax,jnp)
        velocity_forecast=jax.jit(lambda p,b,s,v:velocity_predict(p,(b,s,v)))
    else:
        predict,increment,vector_field=predictor(jac,dataset["dt"],warmup,num["line_quadrature_points"],num["rk_substeps"],jax,jnp)
    def objective(p,b,s,v,indices,alpha):
        pred=predict(p,(b,s,v),alpha); error=(pred[:,warmup:]-b[:,warmup:])/jnp.asarray(loss_scale)
        vertices=b.reshape(-1,n)[indices]; loop=increment(p,vertices,jnp.roll(vertices,-1,axis=1)).sum(axis=1)
        trajectory_loss=jnp.mean(error**2); loop_loss=jnp.mean((loop/jnp.asarray(loss_scale))**2)
        return trajectory_loss+tr["loop_weight"]*loop_loss,(trajectory_loss,loop_loss)
    loss_grad=jax.jit(jax.value_and_grad(objective,has_aux=True)); forecast=jax.jit(lambda p,b,s,v:predict(p,(b,s,v),0.))
    if normalized:
        # Bound the largest possible physical-J amplification introduced by
        # J_x=D J_z D^-1 (JODE) or J_x=D A (output-only sODE).
        physical_multiplier=float(np.max(physical_scale)) if mode=="output_only" else float(np.max(physical_scale)/np.min(physical_scale))
    else: physical_multiplier=float(np.max(physical_scale)) if mode=="output_only" else 1.0
    update_clip_norm=tr["physical_update_clip_norm"]/physical_multiplier
    optimizer=optax.chain(
        optax.clip_by_global_norm(tr["gradient_clip_norm"]),
        optax.adamw(tr["learning_rate"],weight_decay=tr["weight_decay"]),
        # Adam normalizes a large first gradient back to an update close to
        # the learning rate.  Clip the resulting parameter update as a shared
        # trust region for physical-coordinate JODE and sODE rollouts.
        optax.clip_by_global_norm(update_clip_norm),
    ); state=optimizer.init(params)
    @jax.jit
    def update(p,state,g):
        changes,state=optimizer.update(g,state,p); return optax.apply_updates(p,changes),state
    def forecast_batches(p,split):
        parts=[]
        for start in range(0,len(w[split]),tr["batch_size"]):
            batch=tuple(jnp.asarray(x[start:start+tr["batch_size"]]) for x in prepared[split])
            parts.append(np.asarray(forecast(p,*batch)))
        return np.concatenate(parts)
    to_physical=lambda x:np.asarray(x)*coordinate_scale+coordinate_center
    raw_jacobian=jax.jit(lambda p,x:matrix(p,x,physical_scale,"none",jax,jnp,normalized))
    coordinate_jacobian=jax.jit(lambda p,x:jac(p,x))
    evaluate_field=jax.jit(lambda p,b,s,v,x:vector_field(p,(b,s,v),x))
    def dynamics_batches(p,split):
        raw=[]; physical=[]; fields=[]; rollout_velocities=[]
        for start in range(0,len(w[split]),tr["batch_size"]):
            stop=start+tr["batch_size"]; points=jnp.asarray(w[split][start:stop])
            batch=tuple(jnp.asarray(x[start:stop]) for x in prepared[split])
            raw.append(np.asarray(raw_jacobian(p,points)))
            coordinate=np.asarray(coordinate_jacobian(p,points)); physical.append(jacobian_to_physical(coordinate,coordinate_scale))
            fields.append(np.asarray(evaluate_field(p,*batch,points))*coordinate_scale)
            if velocity_forecast is not None:
                rollout_velocities.append(np.asarray(velocity_forecast(p,*batch))*coordinate_scale)
        velocities=np.concatenate(rollout_velocities) if rollout_velocities else None
        return np.concatenate(raw),np.concatenate(physical),np.concatenate(fields),velocities
    rng=np.random.default_rng(seed); bs=tr["batch_size"]; steps_epoch=len(w["train"])//bs
    first=tuple(jnp.asarray(x[:bs]) for x in prepared["train"]); first_indices=jnp.asarray(rng.integers(0,bs*w["train"].shape[1],size=(bs,tr["loop_vertices"])))
    (first_loss,first_components),first_grads=loss_grad(params,*first,first_indices,1.0)
    jax.block_until_ready(first_grads)
    if not np.isfinite(float(first_loss)): raise FloatingPointError("Preflight loss is non-finite")
    gradient_norm=float(optax.global_norm(first_grads))
    if not np.isfinite(gradient_norm): raise FloatingPointError("Preflight gradient is non-finite")
    if check_only:
        free_loss=None; free_gradient_norm=None
        if green_rollout:
            (free_loss,free_components),free_grads=loss_grad(params,*first,first_indices,0.0)
            jax.block_until_ready(free_grads); free_gradient_norm=float(optax.global_norm(free_grads))
            if not np.isfinite(float(free_loss)) or not np.isfinite(free_gradient_norm):
                raise FloatingPointError("Green free-rollout preflight is non-finite")
        candidate,_=update(params,state,first_grads)
        (post_loss,post_components),_=loss_grad(candidate,*first,first_indices,1.0); jax.block_until_ready(post_loss)
        prediction=np.asarray(forecast(candidate,*first))
        if not np.isfinite(float(post_loss)) or not np.isfinite(prediction).all(): raise FloatingPointError("Post-update check is non-finite")
        result={"arm":arm,"seed":seed,"status":"check_passed","jacobian_scaling_mode":mode,"trajectory_solver":"green_velocity_rk38" if green_rollout else "anchor_field_rk4","loss":float(first_loss),"trajectory_loss":float(first_components[0]),"normalized_loop_loss":float(first_components[1]),"gradient_global_norm":gradient_norm,"free_rollout_loss":float(free_loss) if free_loss is not None else None,"free_rollout_gradient_global_norm":free_gradient_norm,"physical_update_clip_norm":tr["physical_update_clip_norm"],"effective_parameter_update_clip_norm":update_clip_norm,"post_update_loss":float(post_loss),"post_update_trajectory_loss":float(post_components[0]),"post_update_normalized_loop_loss":float(post_components[1]),"prediction_shape":list(prediction.shape),"environment":environment(device,jax)}; dump(out/"check.json",result); return result
    decay=max(1,int(tr.get("teacher_forcing_steps",round(tr["max_epochs"]*steps_epoch*tr["teacher_forcing_fraction"])))); step=0; best=float("inf"); bestp=params; ref=None; bad=0; history=[]; started=time.perf_counter()
    for epoch in range(1,tr["max_epochs"]+1):
        order=rng.permutation(len(w["train"])); last_loss=None; last_components=None
        for offset in range(0,len(order)-bs+1,bs):
            ix=order[offset:offset+bs]; batch=tuple(jnp.asarray(x[ix]) for x in prepared["train"]); alpha=max(0.,1-step/decay)
            li=rng.integers(0,bs*w["train"].shape[1],size=(bs,tr["loop_vertices"]))
            (loss,components),grads=loss_grad(params,*batch,jnp.asarray(li),alpha); params,state=update(params,state,grads); last_loss=loss; last_components=components; step+=1
        last=float(last_loss); last_trajectory=float(last_components[0]); last_loop=float(last_components[1])
        pred=to_physical(forecast_batches(params,"val")); val=float(np.mean((pred[:,warmup:]-physical_w["val"][:,warmup:])**2))
        if not np.isfinite([last,val]).all(): raise FloatingPointError(f"Nonfinite epoch {epoch}")
        if val<best: best,bestp=val,params; save_params(out/"best_params.npz",bestp)
        if epoch>=tr["plateau_start_epoch"]:
            if ref is None or val<=ref*(1-tr["plateau_min_relative_improvement"]): ref,bad=val,0
            else: bad+=1
        elapsed=time.perf_counter()-started; history.append((epoch,step,last,last_trajectory,last_loop,val,bad,elapsed))
        save_params(out/"last_params.npz",params); save_history(out/"history.csv",history)
        dump(out/"progress.json",{"status":"running","arm":arm,"seed":seed,"epoch":epoch,"optimizer_steps":step,"train_loss":last,"train_trajectory_loss":last_trajectory,"train_normalized_loop_loss":last_loop,"validation_raw_mse":val,"best_validation_raw_mse":best,"bad_checks":bad,"elapsed_seconds":elapsed,"updated_utc":datetime.now(timezone.utc).isoformat()})
        if bad>=tr["plateau_patience"]: break
    metrics={"arm":arm,"seed":seed,"jacobian_scaling_mode":mode,"best_validation_raw_mse":best,"epochs_completed":len(history),"optimizer_steps":step,"training_seconds":time.perf_counter()-started,"trajectory_solver":"green_velocity_rk38" if green_rollout else "anchor_field_rk4","loop_loss_normalization":"normalized_coordinate" if normalized else "channel_range","loop_weight":tr["loop_weight"],"physical_update_clip_norm":tr["physical_update_clip_norm"],"train_only_channel_normalization":normalized}; arrays={}; dynamics={"time_seconds":np.arange(w["train"].shape[1])*dataset["dt"],"channels":np.asarray(dataset["channels"]),"training_channel_range":physical_scale,"normalization_center":coordinate_center,"normalization_scale":coordinate_scale}
    for split in ("val","test"):
        pred=to_physical(forecast_batches(bestp,split)); truth=physical_w[split]; error=pred[:,warmup:]-truth[:,warmup:]
        arrays[split+"_true"]=truth; arrays[split+"_pred"]=pred; arrays[split+"_error"]=pred-truth
        raw,physical,fields,velocities=dynamics_batches(bestp,split); dynamics[split+"_raw_A"]=raw; dynamics[split+"_physical_J"]=physical; dynamics[split+"_vector_field"]=fields
        if velocities is not None: dynamics[split+"_green_rollout_velocity"]=velocities
        metrics[split+"_raw_mse"]=float(np.mean(error**2)); metrics[split+"_scaled_mse"]=float(np.mean((error/physical_scale)**2)); metrics[split+"_channel_mse"]=np.mean(error**2,axis=(0,1)).tolist(); metrics[split+"_finite_fraction"]=float(np.isfinite(pred).all(axis=(1,2)).mean())
    baseline=zero_j_baseline(dataset,scale)
    for split in ("val","test"):
        metrics[split+"_zero_j_raw_mse"]=baseline[split+"_raw_mse"]
        metrics[split+"_improvement_over_zero_j_fraction"]=1-metrics[split+"_raw_mse"]/baseline[split+"_raw_mse"]
    np.savez_compressed(out/"predictions.npz",**arrays); metrics["environment"]=environment(device,jax); dump(out/"metrics.json",metrics)
    np.savez_compressed(out/"dynamics.npz",**dynamics)
    dump(out/"dynamics_metadata.json",{"arm":arm,"seed":seed,"jacobian_scaling_mode":mode,"checkpoint":"best_params.npz","trajectory_solver":"green_velocity_rk38" if green_rollout else "anchor_field_rk4","raw_A_definition":"direct neural-network output in model coordinates","coordinate_J_definition":"J_z used by the normalized-coordinate ODE","physical_J_definition":"J_x=diag(scale) @ J_z @ diag(scale)^-1; arrays in dynamics.npz are already converted","vector_field_definition":"anchor-conditioned reconstructed field converted to physical ECoG units/second","green_rollout_velocity_definition":"free-rollout physical channel velocity over future samples only" if green_rollout else None,"train_only_normalization":normalized,"splits":{split:dataset["metadata"][split] for split in ("val","test")}})
    save_history(out/"history.csv",history)
    dump(out/"progress.json",{"status":"complete","arm":arm,"seed":seed,"epoch":len(history),"optimizer_steps":step,"best_validation_raw_mse":best,"elapsed_seconds":metrics["training_seconds"],"updated_utc":datetime.now(timezone.utc).isoformat()})
    return metrics

def report(root,channels):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows=[]
    for path in sorted(root.glob("seed-*/*/metrics.json")):
        m=json.loads(path.read_text()); rows.append((m["arm"],m["seed"],m["test_raw_mse"],path.parent))
    fig,ax=plt.subplots(figsize=(6,4),constrained_layout=True)
    for arm,marker in (("jode","o"),("sode","s"),("green_rollout","^"),("gjode","D")):
        selected=[r for r in rows if r[0]==arm]; ax.scatter([r[1] for r in selected],[r[2] for r in selected],label=arm,marker=marker)
    ax.set(xlabel="Seed",ylabel="Held-out raw MSE",title="ECoG JacobianODE rollout comparison"); ax.legend(); fig.savefig(root/"model_comparison.png",dpi=180); plt.close(fig)
    best=min(rows,key=lambda x:x[2]); m=json.loads((best[3]/"metrics.json").read_text()); errors=m["test_channel_mse"]
    fig,ax=plt.subplots(figsize=(9,4),constrained_layout=True); ax.bar(np.arange(len(channels)),errors); ax.set_xticks(np.arange(len(channels)),[str(x) for x in channels],rotation=45); ax.set(xlabel="Original channel",ylabel="Future-window MSE",title=f"Best: {best[0]}, seed {best[1]}"); fig.savefig(root/"channel_quality.png",dpi=180); plt.close(fig)

def main():
    p=argparse.ArgumentParser(); p.add_argument("command",choices=("inspect","check","train")); p.add_argument("--config",type=Path,default=Path(__file__).parent/"configs"/"pilot.json"); p.add_argument("--input-root",type=Path); p.add_argument("--output",type=Path); p.add_argument("--arm",choices=("jode","sode","green_rollout","gjode","both","all"),default="both"); p.add_argument("--device",choices=("cpu","gpu"),default="gpu"); p.add_argument("--resume",action="store_true",help="Skip arms with complete status"); a=p.parse_args()
    cfg=json.loads(a.config.read_text());
    if a.input_root: cfg["data"]["input_root"]=str(a.input_root)
    dataset=build_dataset(discover(cfg["data"]["input_root"]),cfg["data"]); norm=dataset["normalization"]; summary={"channels":list(dataset["channels"]),"source_fs":dataset["source_fs"],"target_fs":dataset["target_fs"],"dt":dataset["dt"],"warmup":dataset["warmup"],"split_unit":dataset["split_unit"],"window_shapes":{k:list(v.shape) for k,v in dataset["windows"].items()},"group_assignment":dataset["assignment"],"preprocessing":dataset["preprocessing"],"normalization":{"enabled":norm["enabled"],"fit_split":norm["fit_split"],"center_method":norm["center_method"],"scale_method":norm["scale_method"]}}; print(json.dumps(summary,indent=2))
    if a.command=="inspect": return
    root=(a.output or Path(__file__).parent/"outputs"/datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S_%fZ")).resolve()
    if root.exists() and not a.resume: raise FileExistsError(f"Output exists; use --resume: {root}")
    manifests={"config.json":cfg,"dataset_summary.json":summary,"input_sha256.json":input_hashes(dataset),"source_revision.json":source_revision()}
    if root.exists():
        for name,current in manifests.items():
            path=root/name
            if not path.exists() or json.loads(path.read_text(encoding="utf-8"))!=current: raise ValueError(f"Cannot resume: {name} is missing or does not match")
    else:
        root.mkdir(parents=True)
        for name,value in manifests.items(): dump(root/name,value)
    scale=np.asarray(norm["physical_channel_range"]); scale_path=root/"training_channel_range.npy"
    if scale_path.exists() and not np.array_equal(np.load(scale_path),scale): raise ValueError("Cannot resume: training channel range does not match")
    if not scale_path.exists(): np.save(scale_path,scale)
    transform_path=root/"train_only_normalization.npz"
    if transform_path.exists():
        saved=np.load(transform_path)
        if not np.array_equal(saved["center"],norm["center"]) or not np.array_equal(saved["scale"],norm["scale"]): raise ValueError("Cannot resume: train-only normalization does not match")
    else: np.savez(transform_path,center=norm["center"],scale=norm["scale"],physical_channel_range=scale,enabled=np.asarray(norm["enabled"]))
    baseline_path=root/"zero_j_baseline.json"; baseline=zero_j_baseline(dataset,scale)
    if baseline_path.exists() and json.loads(baseline_path.read_text(encoding="utf-8"))!=baseline: raise ValueError("Cannot resume: zero-J baseline does not match")
    if not baseline_path.exists(): dump(baseline_path,baseline)
    arms=("jode","sode","green_rollout","gjode") if a.arm=="all" else (("jode","sode") if a.arm=="both" else (a.arm,))
    seeds=cfg["training"]["seeds"][:1] if a.command=="check" else cfg["training"]["seeds"]
    for seed in seeds:
        for arm in arms:
            out=root/f"seed-{seed}"/arm; status_path=out/"status.json"
            if a.resume and status_path.exists() and json.loads(status_path.read_text()).get("status")=="complete":
                expected=out/("check.json" if a.command=="check" else "metrics.json")
                if expected.exists(): continue
            out.mkdir(parents=True,exist_ok=True); dump(status_path,{"status":"running","arm":arm,"seed":seed,"started_utc":datetime.now(timezone.utc).isoformat()})
            try:
                result=train(dataset,scale,cfg,arm,int(seed),out,a.device,a.command=="check")
                dump(status_path,{"status":"complete","arm":arm,"seed":seed,"finished_utc":datetime.now(timezone.utc).isoformat(),"result":result})
            except Exception as error:
                dump(status_path,{"status":"failed","arm":arm,"seed":seed,"failed_utc":datetime.now(timezone.utc).isoformat(),"error":repr(error),"traceback":traceback.format_exc()}); raise
    if a.command=="train": report(root,dataset["channels"])
    print(f"Results: {root}")
if __name__=="__main__": main()
