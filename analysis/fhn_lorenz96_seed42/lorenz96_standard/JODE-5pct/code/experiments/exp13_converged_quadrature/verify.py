"""Recompute physical metrics and validate checkpoint/test/source manifests read-only."""
from pathlib import Path
import json
import numpy as np
from .common import read,digest,ARMS,SEEDS
from .evaluation import metrics
from .reporting import summarize


def verify(output):
    from .run import cached_training
    output=Path(output).resolve();cfg=read(output/'config.json');payload=read(output/'metrics.json')
    if not payload['comparison_complete'] or payload['failures']:raise AssertionError('Comparison incomplete')
    if (output/'sha256.json').exists():
        for relative,h in read(output/'sha256.json').items():
            path=(output/relative).resolve()
            if not path.is_relative_to(output) or digest(path)!=h:raise AssertionError('Archive changed: '+relative)
    if digest(output/'data.npz')!=cfg['source_data_sha256']:raise AssertionError('Data changed')
    for relative,h in read(output/'launch_manifest.json')['sources_sha256'].items():
        path=(output/'source_snapshot'/relative).resolve()
        if not path.is_relative_to((output/'source_snapshot').resolve()) or digest(path)!=h:raise AssertionError('Source snapshot changed')
    expected={(arm,seed) for arm in cfg['arms'] for seed in cfg['model_seeds']}
    if {(r['arm'],r['model_seed']) for r in payload['runs']}!=expected or len(payload['runs'])!=len(expected):raise AssertionError('Wrong run count')
    for row in payload['runs']:
        trained=cached_training(output,cfg,row['arm'],row['model_seed'])
        if trained is None:raise AssertionError('Training complete gate missing')
        expected_parameters=4612 if row['arm']=='jacobianode' else 4497
        if row['parameters']!=expected_parameters:raise AssertionError('Parameter count changed')
        folder=(output/row['artifact_directory']).resolve()
        if not folder.is_relative_to(output):raise AssertionError('Unsafe artifact path')
        marker=read(folder/'test_complete.json')
        if marker['experiment_identity']!=cfg['experiment_identity']:raise AssertionError('Test identity changed')
        for name,h in marker['files'].items():
            if digest(folder/name)!=h:raise AssertionError('Test artifact changed')
        with np.load(folder/'predictions.npz',allow_pickle=False) as z:recalculated=metrics(z)
        for key,value in recalculated.items():
            if value is None or isinstance(value,str):
                if row[key]!=value:raise AssertionError('Metric differs: '+key)
            else:np.testing.assert_allclose(row[key],value,rtol=1e-10,atol=1e-12)
    if summarize(payload['runs'],cfg['model_seeds'])!=payload['summary']:raise AssertionError('Summary changed')
    return dict(status='passed',verified_pairs=len(expected),physical_metrics_match=True,
        checkpoint_numerical_gates_passed=True,source_snapshots_verified=True,
        full_five_seed_comparison=cfg['model_seeds']==SEEDS and tuple(cfg['arms'])==ARMS)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('output',type=Path)
    print(json.dumps(verify(parser.parse_args().output),indent=2))
