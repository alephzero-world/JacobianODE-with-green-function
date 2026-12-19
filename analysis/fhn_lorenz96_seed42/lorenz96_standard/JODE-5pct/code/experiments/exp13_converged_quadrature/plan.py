"""Validate the comparison design and frozen training metadata; never train models."""
from pathlib import Path
import hashlib
import json

ROOT=Path(__file__).resolve().parent
REPOSITORY=ROOT.parents[2]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate():
    import numpy as np
    spec=json.loads((ROOT/'design.json').read_text())
    assert spec['status'] in ('implementation_in_progress','implemented','ready')
    assert spec['formal_training_launcher_implemented'] is True
    assert not spec['new_training_started'] and not spec['new_test_predictions_started']
    common=spec['common'];data=spec['data'];arms={a['name']:a for a in spec['arms']}
    assert set(arms)=={'jacobianode','stiff_neuralode'}
    assert common['dtype']=='float64'
    assert common['model_seeds']==[42,43,44,45,46]
    assert spec['planned_model_pairs']==len(arms)*len(common['model_seeds'])==10
    assert spec['maximum_fresh_training_pairs']==10
    assert spec['reuse_verified_completed_stiff_training'] is True
    assert spec['warmstart_incomplete_training'] is False
    for arm in arms.values():
        previous=common['input_dim'];count=0
        for width in arm['hidden_dims']:
            count+=(previous+1)*width;previous=width
        count+=(previous+1)*arm['outputs']
        assert count==arm['parameters']
    assert arms['jacobianode']['parameters']==4612
    assert arms['stiff_neuralode']['parameters']==4497
    assert abs(4612-4497)/4612<.03
    assert arms['jacobianode']['solver']['selected_substeps'] is None
    assert arms['stiff_neuralode']['solver']['selected_tolerance'] is None
    assert spec['preflight']['status']=='not_run'
    assert abs(arms['stiff_neuralode']['time_scale']-data['forecast_steps']*data['dt'])<1e-12
    archive=REPOSITORY/data['archive']
    assert digest(archive/'data.npz')==data['sha256']
    cfg=json.loads((archive/'config.json').read_text())
    for key in ('epsilon','a','dt','t_end','warmup','seq_length','seq_stride','rollout_steps'):
        assert data[key]==cfg[key]
    with np.load(archive/'data.npz',allow_pickle=False) as saved:
        ids={key:saved[key+'_ids'].copy() for key in ('train','val','test')}
        assert [len(ids[k]) for k in ids]==[8,2,2]
        assert len(set(int(i) for group in ids.values() for i in group))==12
        training=saved['values'][ids['train']]
        assert training.shape==(8,601,2)
        ranges=np.ptp(training,axis=(0,1))
        np.testing.assert_allclose(ranges,data['state_range'],rtol=1e-12,atol=1e-12)
    source=spec['source'];provenance_path=REPOSITORY/source['local_provenance']
    assert digest(provenance_path)==source['provenance_sha256']
    provenance=json.loads(provenance_path.read_text())
    assert provenance['commit']==source['commit']
    for name,h in provenance['files_sha256'].items():
        assert digest(provenance_path.parent/name)==h
    ready_path=ROOT/'PREPARATION_VERIFICATION.json'
    ready=json.loads(ready_path.read_text()) if ready_path.exists() else {}
    return dict(design_validation='passed',planned_model_pairs=10,maximum_fresh_training_pairs=10,
        reuse_verified_completed_stiff_training=True,seeds=common['model_seeds'],
        parameters={name:a['parameters'] for name,a in arms.items()},
        primary_comparison=spec['comparisons']['primary'],
        training_range_verified=True,test_values_used_for_scale=False,
        time_scale=arms['stiff_neuralode']['time_scale'],
        julia_environment='installed' if (REPOSITORY/'code/.runtime-v13/runtime.json').exists() else 'pending',
        numerical_preflight=ready.get('status','not_run'),gradient_preflight=ready.get('status','not_run'),
        training_implemented=True,training_started=False,test_evaluated=False)


if __name__=='__main__':
    print(json.dumps(validate(),ensure_ascii=False,indent=2))
