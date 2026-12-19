"""Frozen data, configuration and byte-level run identity for the V13 comparison."""
import copy
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parent
CODE=ROOT.parents[1]
REPO=CODE.parent
ARMS=('jacobianode','stiff_neuralode')
SEEDS=[42,43,44,45,46]
RUNTIME=CODE/'.runtime-v13'


def read(path):
    path = Path(path)
    try:
        contents = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        contents = path.read_text()
    return json.loads(contents)
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def object_digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()
def stamp():return datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y-%m-%d_%H%M%S_%f')


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.partial')
    temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n', encoding="utf-8")
    temporary.replace(path)


def specification():
    from .plan import validate
    validate()
    return read(ROOT/'design.json')


def windows(values,length=25,stride=25):
    import numpy as np
    return np.stack([v[s:s+length] for v in values for s in range(0,len(v)-length+1,stride)])


def load_trainval():
    import numpy as np
    spec=specification();source=REPO/spec['data']['archive']
    if digest(source/'data.npz')!=spec['data']['sha256']:raise ValueError('Frozen data changed')
    with np.load(source/'data.npz',allow_pickle=False) as z:
        data={key:z['values'][z[key+'_ids']].copy() for key in ('train','val')}
    return data,{k:windows(v) for k,v in data.items()}


def runtime_versions():
    return dict(python=platform.python_version(),packages={name:importlib.metadata.version(name)
        for name in ('torch','torchdiffeq','numpy','scipy')},
        julia=read(RUNTIME/'runtime.json') if (RUNTIME/'runtime.json').exists() else None)


def source_hashes():
    from experiments.exp11_architecture_rk4x1.plan import source_hashes as dependencies
    result=dependencies()
    for p in ROOT.rglob('*'):
        if not p.is_file() or any(s in ('outputs','reports','preparation','__pycache__') for s in p.relative_to(ROOT).parts):continue
        if p.name in ('PREPARATION_VERIFICATION.json','DESIGN_VERIFICATION.json','IMPLEMENTATION_STATUS.json'):continue
        result[p.relative_to(REPO).as_posix()]=digest(p)
    for name in ('RUN_V13_CONVERGED.py','PREPARE_V13_CONVERGED.py','SETUP_V13_CONVERGED_ENVIRONMENT.py','CHECK_V13_CONVERGENCE.py'):
        p=REPO/name
        if p.exists():result[name]=digest(p)
    return result


def identity():return object_digest(dict(sources=source_hashes(),runtime=runtime_versions()))


def config(seeds=None,arms=None,require_ready=True):
    spec=specification();selected=list(SEEDS if seeds is None else seeds);chosen=list(ARMS if arms is None else arms)
    if not selected or len(set(selected))!=len(selected) or any(s not in SEEDS for s in selected):raise ValueError('Seeds must be distinct 42..46')
    if not chosen or len(set(chosen))!=len(chosen) or any(a not in ARMS for a in chosen):raise ValueError('Invalid arms')
    d=spec['data'];c=spec['common']
    result=dict(name=spec['name'],model_seeds=selected,arms=chosen,dt=d['dt'],epsilon=d['epsilon'],a=d['a'],
        warmup=15,seq_length=25,seq_stride=25,rollout_steps=100,
        scaling=dict(state_range=d['state_range'],time_scale=1.),
        learning_rate=.001,weight_decay=.0001,gradient_clip_norm=c['gradient_clip_norm'],
        batch_size=16,min_optimizer_steps=720,max_optimizer_steps=14400,validation_every_steps=12,
        plateau_patience=20,plateau_min_relative_improvement=.001,
        loop_weight=.01,loop_points=20,quadrature_points=24,interp_points=4,
        anchor_gauss_points=16,line_gauss_points=24,jacobian_path_rule='piecewise_gauss',
        loss_scaling_enabled=False,output_scaling_enabled=False,input_scaling_enabled=False,
        dtype='float64',threads=1,stiff_time_scale=d['forecast_steps']*d['dt'],
        source_data_sha256=d['sha256'],experiment_identity=identity(),
        ready=False,rk4_substeps=None,julia_tolerance=None)
    if require_ready:
        if not (ROOT/'PREPARATION_VERIFICATION.json').exists():
            raise RuntimeError('Run PREPARE_V13_CONVERGED.py before starting formal training')
        ready=read(ROOT/'PREPARATION_VERIFICATION.json')
        if ready['status']!='passed' or ready['experiment_identity']!=result['experiment_identity']:
            raise ValueError('Preparation is missing or stale; run PREPARE_V13_CONVERGED.py')
        evidence=ROOT/ready['evidence_directory']
        if digest(evidence/'verification.json')!=ready['evidence_sha256']:raise ValueError('Preparation evidence changed')
        result.update(ready=True,rk4_substeps=ready['rk4_substeps'],julia_tolerance=ready['julia_tolerance'])
    return result


def arm_config(cfg,arm):
    if arm not in ARMS:raise ValueError(arm)
    result=copy.deepcopy(cfg);result['arm']=arm
    result['loop_weight']=.01 if arm=='jacobianode' else 0.
    result.update(hidden_dims=[64,64] if arm=='jacobianode' else [29]*6,
        activation='silu' if arm=='jacobianode' else 'gelu_tanh',
        learning_rate=.001 if arm=='jacobianode' else .005,
        weight_decay=.0001 if arm=='jacobianode' else .000001,
        teacher_forcing_decay_steps=720 if arm=='jacobianode' else 0)
    result.update(output_scaling_enabled=arm=='stiff_neuralode',loss_scaling_enabled=arm=='stiff_neuralode',
        state_loss_kind='raw_mse' if arm=='jacobianode' else 'range_normalized_mae',
        parameter_count=4612 if arm=='jacobianode' else 4497,
        gradient_backend='PyTorch discrete autograd' if arm=='jacobianode' else 'SciML InterpolatingAdjoint/ZygoteVJP',
        initialization_policy='Linear-default uniform' if arm=='jacobianode' else 'Glorot uniform, zero biases')
    result['path_quadrature']='spline-weighted piecewise Gauss 16; line/loop Gauss 24' if arm=='jacobianode' else 'not applicable'
    result['scaling']['time_scale']=1. if arm=='jacobianode' else cfg['stiff_time_scale']
    return result
