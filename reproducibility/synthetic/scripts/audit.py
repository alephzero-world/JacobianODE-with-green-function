"""Check all pinned files, checkpoint metadata and row-level and Lorenz diagnostics."""
from fhn_modes import I,read_csv,save
from pathlib import Path
import json,sys,hashlib,platform,re
import numpy as np, scipy, matplotlib
from scipy.fft import rfft,irfft,next_fast_len
root=Path(sys.argv[1]).resolve()
out=Path(sys.argv[2]) if len(sys.argv)>2 else I
out.mkdir(exist_ok=True,parents=True)
sys.path.insert(0,str(root))
from lorenz96_multiscale.analyze_green_all_steps import integrate
from shared.fhn.data import fit_tau_rms_scaling
print('Python',platform.python_version(),'NumPy',np.__version__,'SciPy',scipy.__version__,'Matplotlib',matplotlib.__version__)
models=['JODE','sJODE','gJODE','SPIN','TS-JODE']
benches=['fhn_noise00','fhn_noise05','lorenz96_standard','lorenz96_multiscale']
def js(p):return json.loads(p.read_bytes())
def runfolder(b,m):return root/b/('SPIN-Stage1' if m=='SPIN' else m)
files=read_csv(I/'archive_hashes.csv')
for r in files:
    p=root/r['path']
    assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256'],p
print(len(files),'pinned benchmark files matched SHA-256 inventory')
for name in ['basic_metrics.csv','green_all_horizons.csv','green_key_horizons.csv','green_endpoint_diagnostics.csv']:
    p=root/name if name!='green_endpoint_diagnostics.csv' else root/'lorenz96_multiscale/results'/name
    assert p.read_bytes()==(I/name).read_bytes()
green=read_csv(I/'green_all_horizons.csv')
index={(r['benchmark'],r['model'],int(r['horizon_steps'])):float(r['green_relative_frobenius_error_percent']) for r in green}
assert len(index)==4000
for r in read_csv(I/'green_key_horizons.csv'):
    np.testing.assert_allclose(index[r['benchmark'],r['model'],int(r['horizon_steps'])],float(r['green_relative_frobenius_error_percent']),rtol=1e-12)
checkpoints=[];counts=[]
for b,label in zip(benches,dict.fromkeys(q['benchmark'] for q in green),strict=True):
    manifest=js(root/b/'data/manifest.json')
    a=np.asarray([[index[label,m,h] for h in range(1,201)] for m in models])
    for k,m in enumerate(models):
        d=runfolder(b,m);cfg=js(d/'config.json');metrics=js(d/'metrics.json')
        assert cfg==js(I/b/(d.name+'.json')) and manifest==js(I/b/'manifest.json')
        assert cfg['widths']==[512,512] and cfg['seed']==42
        best=metrics['best_step'];t='';file='metrics.json'
        if (d/'history.csv').exists():
            rows=read_csv(d/'history.csv')
            key='val_selection_mse' if 'val_selection_mse' in rows[0] else 'val_clean_mse'
            row=min([r for r in rows if r[key]],key=lambda r:float(r[key]))
            assert int(row['step'])==best,(b,m,best,row['step'])
            t=round(float(row['elapsed_seconds'])/60,5);file='history.csv'
        else:
            log=(d/'training.log').read_text()
            matches=re.findall(r'step (\d+)/\d+ \| val clean MSE ([0-9.eE+-]+)',log)
            if matches:
                low=min(matches,key=lambda v:float(v[1]))
                assert int(low[0])==best,(m,low,best)
                file='training.log'
        checkpoints.append(dict(benchmark=b,model=m,selected_update=best,selected_min=t,final_update=metrics['optimizer_updates'],
               final_min=metrics['train_seconds']/60,record=file,weights=(d/'best_params.npz').exists()))
        counts.append(dict(benchmark=b,model=m,first=(a.argmin(0)==k).sum(),second=(a.argsort(0)[1]==k).sum()))
save(out/'checkpoints.csv',checkpoints);save(out/'rank_counts.csv',counts)
print('Archive curves, checkpoint records and 140 key horizons matched')
rows=[];saved={(r['benchmark'],r['model'],r['group']):r for r in read_csv(I/'rows_reference.csv')}
for noise,b in zip([0,5],benches[:2]):
    data=np.load(next((root/b/'data').glob('*.npz')))
    if noise == 0:
        g = js(I / 'fhn_geometry.json')
        assert g['trajectory_id'] == int(data['test_ids'][0])
        np.testing.assert_array_equal(g['state'], data['clean_values'][g['trajectory_id'], g['start_index']])
        np.testing.assert_equal(g['duration'], data['times'][g['end_index']] - data['times'][g['start_index']])
        print('Phase portrait initial state and duration matched the clean test archive.')
    tr=data['train_ids'];std=noise/100*np.sqrt(np.mean(data['clean_values'][tr]**2))
    print(b,'noise SD',std)
    np.testing.assert_allclose(data['values'],data['clean_values']+std*np.random.default_rng(20261115).normal(size=data['values'].shape),atol=1e-14)
    ts=fit_tau_rms_scaling(dict(ids=tr,observed=data['values'][tr]),float(data['times'][1]))
    np.testing.assert_allclose(ts['output_row_scale'],js(root/b/'TS-JODE/config.json')['scaling']['output_row_scale'])
    for m in models:
        p=np.load(runfolder(b,m)/'predictions.npz')
        J=p['jacobian_true'];E=p['jacobian_pred']-J
        assert J.shape==(9608,2,2)
        entry=np.sqrt((E**2).mean(0));rr=np.sqrt((E**2).mean((0,2)))
        share=100*(E**2).sum((0,2))/(E**2).sum();ref=100*(J**2).sum((0,2))/(J**2).sum()
        rel=100*np.linalg.norm(E)/np.linalg.norm(J)
        sr=lambda g:saved[f'FHN {noise}%',m,g]
        np.testing.assert_allclose(rel,float(sr('all')['relative_percent']),rtol=1e-12)
        for i,key in enumerate(['dx_dt','dy_dt']):
            np.testing.assert_allclose([rr[i],share[i],ref[i]], [float(sr(key)[col]) for col in ['rmse','error_sq_share_percent','reference_sq_share_percent']],rtol=1e-12)
            for j in range(2):
                np.testing.assert_allclose(entry[i,j],float(sr(f'J[{i+1},{j+1}]')['rmse']),rtol=1e-12)
        rows.append(dict(noise=noise,model=m,full=rel,dx=rr[0],dy=rr[1],ref_dx=ref[0],err_dx=share[0],
                         e11=entry[0,0],e12=entry[0,1],e21=entry[1,0],e22=entry[1,1]))
save(out/'rows.csv',rows)
b=benches[-1];data=np.load(next((root/b/'data').glob('*.npz')));meta=js(root/b/'data/manifest.json')
dt=meta['dt'];v=data['values'][data['train_ids']];ranges=np.ptp(v,axis=(0,1));v=v[:,round(5/dt):]
v=v-v.mean(1,keepdims=True);n=next_fast_len(2*v.shape[1]);ft=rfft(v,n=n,axis=1)
acf=irfft(ft*ft.conj(),n=n,axis=1)[:,:400];acf=(acf/acf[:,:1]).mean(0)
lag=np.argmax(acf<=np.exp(-1),axis=0)
np.testing.assert_allclose(lag*dt,meta['measured_channel_efold_times'])
np.testing.assert_allclose(np.power(30,(1+np.sin(np.arange(12)*np.pi/6))/2),meta['rate'])
print('ACF values reproduced',lag)
D=ranges[None,:]/ranges[:,None];diag=[]
origin_groups = []
for m in models:
    folder=runfolder(b,m);p=np.load(folder/'predictions.npz')
    c=js(folder/'config.json')['scaling']
    np.testing.assert_allclose(c.get('range',c.get('yScale')),ranges)
    ref,est=[integrate(p['green_path_jacobian_'+k],dt)*D for k in ('true','pred')]
    norm=lambda x:np.linalg.norm(x,axis=(-2,-1))
    starts = p["green_origin_start_indices"]
    trajectories = p["green_origin_trajectory_ids"]
    origin_pairs = np.column_stack((trajectories, starts))
    if m == "JODE":
        common_pairs = origin_pairs
        np.testing.assert_array_equal(np.unique(starts, return_counts=True),
                                      [[0, 10662, 21324], [8, 8, 8]])
        np.testing.assert_array_equal(np.unique(origin_pairs, axis=0).shape, (24, 2))
        identity = np.eye(ref.shape[-1])
        endpoints = ref[:, [99, 199]]
        identity_percent = 100 * (norm(identity - endpoints) / norm(endpoints)).mean(axis=0)
        np.testing.assert_array_equal(np.round(identity_percent, 2), [105.65, 102.74])
        print("L96-M identity baseline at 100 and 200 steps (%):", identity_percent)
    np.testing.assert_array_equal(origin_pairs, common_pairs)
    for r in read_csv(I/'green_endpoint_diagnostics.csv'):
        if r['model']!=m: continue
        h=int(r['step']);a=est[:,h-1];z=ref[:,h-1]
        an,zn,en=norm(a),norm(z),norm(a-z)
        numbers=[np.mean(abs(a-z)),np.mean(en/zn),np.mean(zn**2),np.mean(an**2)]
        keys=['mean_green_absolute_entry_error','mean_green_relative_frobenius_error','true_endpoint_mean_frobenius_squared','predicted_endpoint_mean_frobenius_squared']
        np.testing.assert_allclose(numbers,[float(r[k]) for k in keys],rtol=1e-11)
        gain=an/zn;cos=(a*z).sum((1,2))/(an*zn)
        np.testing.assert_allclose((en/zn)**2,1+gain**2-2*gain*cos,atol=1e-13)
        diag.append(dict(model=m,step=h,relative_pct=numbers[1]*100,mae=numbers[0],true_rms=np.sqrt(numbers[2]),pred_rms=np.sqrt(numbers[3]),
                median_ratio=np.median(gain),median_cos=np.median(cos),over_count=(gain>1).sum(),median_percent=np.median(en/zn)*100,
                pooled_pct=100*np.linalg.norm(en)/np.linalg.norm(zn)))
        if h in (100, 200):
            relative = 100 * en / zn
            for group, mask in (("initial", starts == 0), ("later", starts > 0)):
                origin_groups.append(dict(model=m, step=h, group=group, count=int(mask.sum()),
                                          relative_pct=relative[mask].mean()))
save(out/'endpoint.csv',diag)
save(out/'lorenz_origin_groups.csv', origin_groups)
print('All 35 endpoint rows matched. Origin-wise norm and cosine identity passed.')
print("L96-M errors regrouped at 100 and 200 steps for the same 24 origins.")
