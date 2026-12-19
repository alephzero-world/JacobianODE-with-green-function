"""Reuse completed identical Stiff Neural ODE training with verified provenance."""
import ast
from pathlib import Path
import shutil
from .common import ROOT,REPO,read,write,digest,object_digest,arm_config


def training_algorithm(text):
    """Normalize only row/console logging; all optimizer and selection code must match."""
    tree=ast.parse(text);function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='train')
    class LoggingOnly(ast.NodeTransformer):
        def visit_Assign(self,node):
            if any(isinstance(n,ast.Name) and n.id in ('row','patience') for n in node.targets):return None
            return self.generic_visit(node)
        def visit_Expr(self,node):
            if isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Name) and node.value.func.id=='print':return None
            return self.generic_visit(node)
        def visit_If(self,node):
            node=self.generic_visit(node)
            return node if node.body else None
    return ast.dump(LoggingOnly().visit(function),include_attributes=False)


def eligible(source,cfg,seed):
    source=Path(source)
    marker=source/'stiff_neuralode'/f'seed-{seed}'/'training_complete.json'
    if not marker.exists():return None
    old_cfg=read(source/'config.json');record=read(marker)
    folder=(source/record['artifact_directory']).resolve()
    if not folder.is_relative_to((source/'stiff_neuralode'/f'seed-{seed}').resolve()):raise ValueError('Unsafe reference path')
    old=read(folder/'config.json');new=arm_config(cfg,'stiff_neuralode')
    from .run import TRAIN_FILES
    if record['experiment_identity']!=old_cfg['experiment_identity'] or record['config_sha256']!=object_digest(old):
        raise ValueError('Reference configuration identity changed')
    if set(record['files'])!=set(TRAIN_FILES):raise ValueError('Incomplete reference artifact manifest')
    for name,h in record['files'].items():
        if digest(folder/name)!=h:raise ValueError('Reference training artifact changed: '+name)
    row=read(folder/'train_metrics.json')
    if (row['arm'],row['model_seed'])!=('stiff_neuralode',seed) or not read(folder/'checkpoint_gate.json')['passed']:
        raise ValueError('Reference method/seed/checkpoint gate differs')
    fields=('dt','epsilon','a','warmup','seq_length','seq_stride','rollout_steps','hidden_dims','activation',
        'scaling','stiff_time_scale','learning_rate','weight_decay','gradient_clip_norm','batch_size',
        'min_optimizer_steps','max_optimizer_steps','validation_every_steps','plateau_patience',
        'plateau_min_relative_improvement','teacher_forcing_decay_steps','loop_weight','dtype','threads',
        'julia_tolerance','input_scaling_enabled','output_scaling_enabled','loss_scaling_enabled','source_data_sha256')
    if any(old.get(k)!=new.get(k) for k in fields):return None
    # The model and native solver/adjoint implementation must be byte-identical.
    old_prefix='code/experiments/exp13_method_comparison/'
    source_manifest=read(source/'launch_manifest.json')['sources_sha256']
    for relative,h in source_manifest.items():
        path=(source/'source_snapshot'/relative).resolve()
        if not path.is_relative_to((source/'source_snapshot').resolve()) or digest(path)!=h:
            raise ValueError('Reference source snapshot changed')
    for name in ('models.py','julia/worker.jl','julia/Project.toml','julia/Manifest.toml'):
        if digest(source/'source_snapshot'/old_prefix/name)!=digest(ROOT/name):return None
    if training_algorithm((source/'source_snapshot'/old_prefix/'learning.py').read_text())!=training_algorithm((ROOT/'learning.py').read_text()):return None
    return row,folder


def reuse(output,cfg,seed):
    if not cfg.get('reuse_verified_stiff_training',True):return None
    source=REPO/read(ROOT/'design.json')['numerical_revision']['source_run']
    found=eligible(source,cfg,seed)
    if found is None:return None
    row,original=found;pair=output/'stiff_neuralode'/f'seed-{seed}';folder=pair/'verified-reference'
    folder.mkdir(parents=True,exist_ok=False)
    shutil.copytree(original,folder/'original')
    shutil.copytree(source/'source_snapshot',folder/'original_source_snapshot')
    shutil.copy2(source/'launch_manifest.json',folder/'original_launch_manifest.json')
    for name in ('initial_parameters.npy','best.pt','last.pt','history.csv'):
        shutil.copy2(original/name,folder/name)
    acfg=arm_config(cfg,'stiff_neuralode');write(folder/'config.json',acfg)
    gate=read(original/'checkpoint_gate.json')
    gate.update(reused_identical_control=True,original_gate_sha256=digest(original/'checkpoint_gate.json'))
    write(folder/'checkpoint_gate.json',gate)
    final={**row,'artifact_directory':folder.relative_to(output).as_posix(),
        'experiment_identity':cfg['experiment_identity'],'reused_training':True,
        'original_training_experiment_identity':row['experiment_identity'],
        'reference_training_directory':original.relative_to(REPO).as_posix(),
        'new_optimizer_updates':0,'same_training_algorithm_verified':True}
    write(folder/'train_metrics.json',final)
    write(folder/'reference_provenance.json',dict(source_run=source.relative_to(REPO).as_posix(),seed=seed,
        original_training_complete_sha256=digest(source/'stiff_neuralode'/f'seed-{seed}'/'training_complete.json'),
        original_files_sha256={p.name:digest(p) for p in original.iterdir() if p.is_file()},
        verified_native_model_solver_and_lockfiles=True,training_algorithm_matches_except_logging=True,
        new_optimizer_updates=0,no_incomplete_checkpoint_warmstart=True))
    from .run import TRAIN_FILES
    write(pair/'training_complete.json',dict(experiment_identity=cfg['experiment_identity'],
        config_sha256=object_digest(acfg),artifact_directory=final['artifact_directory'],
        files={name:digest(folder/name) for name in TRAIN_FILES}))
    print(f'Stiff Neural ODE seed {seed}: reused verified completed training; no optimizer updates.',flush=True)
    return final
