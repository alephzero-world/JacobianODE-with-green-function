"""Two native methods, five seeds each, with fail-closed preparation and test gates."""
import argparse
import contextlib
from pathlib import Path
import random
import shutil
import time
import traceback
from .common import ROOT,REPO,ARMS,SEEDS,read,write,digest,object_digest,source_hashes,config,arm_config,load_trainval,windows,stamp

TRAIN_FILES=('config.json','initial_parameters.npy','best.pt','last.pt','history.csv','train_metrics.json','checkpoint_gate.json')
TEST_FILES=('predictions.npz','test_metrics.json')


class CheckpointGateError(AssertionError):pass


def cached_training(output,cfg,arm,seed):
    marker=output/arm/f'seed-{seed}'/'training_complete.json'
    if not marker.exists():return None
    record=read(marker)
    if record['experiment_identity']!=cfg['experiment_identity'] or record['config_sha256']!=object_digest(arm_config(cfg,arm)):
        raise ValueError('Completed training configuration changed')
    folder=(output/record['artifact_directory']).resolve()
    if not folder.is_relative_to((output/arm/f'seed-{seed}').resolve()) or set(record['files'])!=set(TRAIN_FILES):
        raise ValueError('Unsafe/incomplete training manifest')
    for name,h in record['files'].items():
        if digest(folder/name)!=h:raise ValueError('Training artifact changed: '+name)
    row=read(folder/'train_metrics.json')
    if (row['arm'],row['model_seed'])!=(arm,seed) or not read(folder/'checkpoint_gate.json')['passed']:
        raise ValueError('Training/checkpoint gate identity changed')
    return row


def initialize(output,cfg):
    output.mkdir(parents=True,exist_ok=False);write(output/'config.json',cfg)
    source=REPO/read(ROOT/'design.json')['data']['archive']
    shutil.copy2(source/'data.npz',output/'data.npz')
    hashes=source_hashes()
    for relative in hashes:
        destination=output/'source_snapshot'/relative;destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(REPO/relative,destination)
    ready=read(ROOT/'PREPARATION_VERIFICATION.json')
    shutil.copytree(ROOT/ready['evidence_directory'],output/'preparation_evidence')
    write(output/'launch_manifest.json',dict(sources_sha256=hashes,experiment_identity=cfg['experiment_identity'],
        data_sha256=cfg['source_data_sha256'],preparation_evidence_sha256=ready['evidence_sha256'],
        jacobianode_warmstart=False,
        verified_completed_stiff_training_reuse=cfg.get('reuse_verified_stiff_training',True),
        reuse_provenance='per model reference_provenance.json when a completed control is reused',
        comparison='JacobianODE 2x64 SiLU vs Stiff Neural ODE 6x29 GELU',
        ordinary_neuralode_control_included=False))


def validate_resume(output,cfg):
    if read(output/'config.json')!=cfg:raise ValueError('Resume config/code/runtime differs')
    if digest(output/'data.npz')!=cfg['source_data_sha256']:raise ValueError('Frozen data changed')
    hashes=read(output/'launch_manifest.json')['sources_sha256']
    if hashes!=source_hashes():raise ValueError('Source changed since launch')
    for relative,h in hashes.items():
        if digest(output/'source_snapshot'/relative)!=h:raise ValueError('Source snapshot changed')


def status(output,cfg,trained,failures,state,test_started=False):
    payload=dict(status=state,completed_training_pairs=len(trained),planned_training_pairs=len(cfg['arms'])*len(cfg['model_seeds']),
        failures=failures,test_evaluation_started=test_started)
    write(output/'run_status.json',payload)
    if not test_started:
        (output/'README.ko.md').write_text('# V13 실행 진행 상태\n\n'+
            f"상태: {state}. 완료한 학습 {len(trained)}/{payload['planned_training_pairs']}.\n\n"+
            '모든 예정 학습과 train/validation gate를 통과한 뒤 새 test 예측을 계산한다.\n')


def load_test(output):
    import numpy as np
    with np.load(output/'data.npz',allow_pickle=False) as z:return z['values'][z['test_ids']].copy()


def archive(output):
    destination=ROOT/'reports'/output.name
    if destination.exists():destination=ROOT/'reports'/(output.name+'-verified-'+stamp())
    shutil.copytree(output,destination)
    hashes={p.relative_to(destination).as_posix():digest(p) for p in sorted(destination.rglob('*')) if p.is_file()}
    write(destination/'sha256.json',hashes)
    return destination


def execute(cfg,output,resume=False):
    import numpy as np
    import torch
    from .backends import Backend,JuliaWorker
    from .learning import train
    from .checks import gradient_check,prediction_checks
    from .evaluation import evaluate
    from .reporting import save_report
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
    output=Path(output).resolve()
    if resume:validate_resume(output,cfg)
    else:initialize(output,cfg)
    data,batches=load_trainval();trained=[];tested=[];failures=[];test_started=False
    print(f'V13 output: {output}',flush=True)
    need_julia='stiff_neuralode' in cfg['arms']
    try:
        with JuliaWorker() if need_julia else contextlib.nullcontext(None) as worker:
            if worker:write(output/'julia_runtime.json',dict(**worker.info,startup_seconds=worker.startup_seconds))
            for seed in cfg['model_seeds']:
                for arm in cfg['arms']:
                    cached=cached_training(output,cfg,arm,seed)
                    if cached is not None:trained.append(cached);continue
                    if arm=='stiff_neuralode':
                        from .control_reuse import reuse
                        reference=reuse(output,cfg,seed)
                        if reference is not None:trained.append(reference);continue
                    acfg=arm_config(cfg,arm);pair=output/arm/f'seed-{seed}'
                    folder=pair if not pair.exists() else pair/('attempt-'+stamp())
                    folder.mkdir(parents=True,exist_ok=False);write(folder/'config.json',acfg)
                    status(output,cfg,trained,failures,'training')
                    try:
                        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
                        backend=Backend(acfg,seed,worker);np.save(folder/'initial_parameters.npy',backend.theta.detach().numpy())
                        row=train(backend,batches,seed,folder);backend.training_alpha=0.
                        gradient=gradient_check(backend,batches['train'][:2]);numerical=prediction_checks(backend,data,batches)
                        gate=dict(passed=bool(gradient['passed'] and numerical['passed']),gradient=gradient,numerical=numerical,test_used=False)
                        write(folder/'checkpoint_gate.json',gate)
                        if not gate['passed']:
                            reasons=[]
                            if not gradient['passed']:reasons.append('loss gradient')
                            for item in numerical['rows']:
                                if not item['integration_passed']:reasons.append(item['split']+'/'+item['horizon']+' time integration')
                                if not item.get('path_passed',True):reasons.append(item['split']+'/'+item['horizon']+' path quadrature')
                            raise CheckpointGateError('Best checkpoint failed: '+', '.join(reasons)+'; details: '+str(folder/'checkpoint_gate.json'))
                        row.update(artifact_directory=folder.relative_to(output).as_posix(),reused_training=False,new_optimizer_updates=row['optimizer_steps'])
                        write(folder/'train_metrics.json',row)
                        write(pair/'training_complete.json',dict(experiment_identity=cfg['experiment_identity'],
                            config_sha256=object_digest(acfg),artifact_directory=row['artifact_directory'],
                            files={name:digest(folder/name) for name in TRAIN_FILES}))
                        trained.append(row)
                    except Exception as exc:
                        failure=dict(phase='checkpoint_gate' if isinstance(exc,CheckpointGateError) else 'training',arm=arm,seed=seed,error=type(exc).__name__+': '+str(exc))
                        failures.append(failure);write(folder/'failure.json',failure)
                        (folder/'traceback.txt').write_text(traceback.format_exc());print(failure,flush=True)
                        status(output,cfg,trained,failures,'checkpoint_gate_failed' if isinstance(exc,CheckpointGateError) else 'training_incomplete')
                        print('Stopped before remaining training runs. New test predictions remain closed.',flush=True)
                        return 1
            if failures:
                status(output,cfg,trained,failures,'training_incomplete')
                print('New test predictions were not opened: training/gate failures remain.',flush=True);return 1
            expected={(a,s) for a in cfg['arms'] for s in cfg['model_seeds']}
            if {(r['arm'],r['model_seed']) for r in trained}!=expected:raise AssertionError('Training gate count differs')
            test_started=True;status(output,cfg,trained,failures,'test_evaluation',True)
            test=load_test(output);test_windows=windows(test)
            for row in trained:
                folder=output/row['artifact_directory'];marker=folder/'test_complete.json'
                if marker.exists():
                    record=read(marker)
                    if set(record['files'])!=set(TEST_FILES) or record['experiment_identity']!=cfg['experiment_identity']:raise ValueError('Test cache identity differs')
                    for name,h in record['files'].items():
                        if digest(folder/name)!=h:raise ValueError('Test cache changed')
                    tested.append(read(folder/'test_metrics.json'));continue
                try:
                    backend=Backend(arm_config(cfg,row['arm']),row['model_seed'],worker)
                    saved=torch.load(folder/'best.pt',weights_only=True,map_location='cpu')
                    with torch.no_grad():backend.theta.copy_(saved['theta'])
                    started=time.perf_counter();measured=evaluate(backend,test,test_windows,folder)
                    final={**row,**measured,'evaluation_elapsed_seconds':time.perf_counter()-started}
                    write(folder/'test_metrics.json',final)
                    write(marker,dict(experiment_identity=cfg['experiment_identity'],files={name:digest(folder/name) for name in TEST_FILES}))
                    tested.append(final)
                except Exception as exc:
                    failure=dict(phase='test',arm=row['arm'],seed=row['model_seed'],error=str(exc));failures.append(failure);write(folder/'test_failure.json',failure)
            payload=save_report(output,cfg,tested,failures)
            status(output,cfg,trained,failures,payload['status'],True)
            if payload['comparison_complete']:
                from .verify import verify
                write(output/'verification.json',verify(output))
            destination=archive(output)
            print(f'Finished: {destination/"README.ko.md"}',flush=True)
            return 0 if payload['comparison_complete'] else 1
    except BaseException as exc:
        status(output,cfg,trained,failures+[dict(error=str(exc))],
            'interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',test_started)
        raise


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dry-run',action='store_true');parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--model-seeds',type=int,nargs='+');parser.add_argument('--arms',choices=ARMS,nargs='+')
    parser.add_argument('--output',type=Path);parser.add_argument('--resume-output',type=Path)
    args=parser.parse_args(argv)
    if args.output and args.resume_output:parser.error('Choose output or resume-output')
    if args.dry_run:
        import json
        cfg=config(args.model_seeds,args.arms,require_ready=False)
        print(json.dumps(dict(arms=cfg['arms'],seeds=cfg['model_seeds'],planned_model_pairs=len(cfg['arms'])*len(cfg['model_seeds']),
            maximum_fresh_training_pairs=len(cfg['arms'])*len(cfg['model_seeds']),verified_completed_stiff_training_reuse=True,
            architectures={'jacobianode':'2x64 SiLU / 4612','stiff_neuralode':'6x29 GELU / 4497'},
            numerical_preparation='required before formal training',training_started=False),indent=2));return 0
    if args.prepare:
        from .prepare import prepare
        prepare(args.output);return 0
    cfg=config(args.model_seeds,args.arms)
    from experiments.exp07_scaling_ablation.power import keep_system_awake
    with keep_system_awake():return execute(cfg,args.resume_output or args.output or ROOT/'outputs'/('v13-converged-'+stamp()),resume=args.resume_output is not None)


if __name__=='__main__':raise SystemExit(main())
