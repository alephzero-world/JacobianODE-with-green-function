"""Replay phase-balanced FHN directions from the ten fixed checkpoints.
Input: pinned benchmark root, and optional output directory. No GPU or training.
Numerical kernels adapted from the team's evaluate_spin_directions.py and
reanalyze_fhn_breakdowns.py, with a common test for all five architectures.
"""
from pathlib import Path
import csv, json, sys, hashlib
import numpy as np
from scipy.special import expit
BASE=Path(__file__).resolve().parents[1]
I=BASE/'inputs'
EPSILON=.01
HORIZONS=(1,5,10)
def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def save(file,rows):
    with file.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def expm2(matrix):
    """Closed-form exponential for the small real 2x2 midpoint increments."""
    eye = np.eye(2)
    half_trace = np.trace(matrix, axis1=-2, axis2=-1) / 2
    b = matrix - half_trace[:, None, None] * eye
    delta = np.lib.scimath.sqrt(b[:, 0, 0] ** 2 + b[:, 0, 1] * b[:, 1, 0])
    sinc_h = np.ones_like(delta)
    np.divide(np.sinh(delta), delta, out=sinc_h, where=delta != 0)
    result = np.exp(half_trace)[:, None, None] * (
        np.cosh(delta)[:, None, None] * eye + sinc_h[:, None, None] * b)
    if not np.isfinite(result).all() or np.max(abs(result.imag)) > 1e-12:
        raise ValueError("Numerical failure in midpoint matrix exponential")
    return result.real


def modes(j, states, factor):
    alpha = 1 - states[:, 0]**2
    stable = (alpha < 0) & (alpha**2 >= EPSILON / .05)
    eig, vec = np.linalg.eig(j[stable] * factor)
    assert np.all(eig.real < 0) and np.all(eig.imag == 0)
    order = np.argsort(abs(eig), axis=-1)
    vectors = np.zeros_like(j)
    vectors[stable] = np.take_along_axis(vec, order[:, None, :], axis=-1).real
    return stable, vectors


def true_jacobian(states):
    result = np.zeros(states.shape[:-1] + (2, 2))
    result[..., 0, 0] = (1 - states[..., 0] ** 2) / EPSILON
    result[..., 0, 1] = -1 / EPSILON
    result[..., 1, 0] = 1
    return result


def augmented_rhs(state):
    x, y = state[:, :2].T
    velocity = np.column_stack(((x - x**3 / 3 - y) / EPSILON, x + .5))
    derivative = true_jacobian(state[:, :2]) @ state[:, 2:].reshape(-1, 2, 2)
    return np.column_stack((velocity, derivative.reshape(-1, 4)))


def reference_grid(origins, dt, resolution=512):
    """A fine RK4 grid for the clean FHN path and its variational equation."""
    step = dt / resolution
    state = np.column_stack((origins, np.broadcast_to(np.eye(2).ravel(), (len(origins), 4))))
    states = np.empty((10 * resolution + 1, len(origins), 6))
    slopes = np.empty_like(states)
    for i in range(len(states) - 1):
        states[i] = state
        k1 = augmented_rhs(state)
        slopes[i] = k1
        k2 = augmented_rhs(state + step * k1 / 2)
        k3 = augmented_rhs(state + step * k2 / 2)
        k4 = augmented_rhs(state + step * k3)
        state = state + step * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    states[-1], slopes[-1] = state, augmented_rhs(state)
    truth = states[np.asarray(HORIZONS) * resolution, :, 2:].transpose(1, 0, 2)
    return states[:, :, :2], slopes[:, :, :2], truth.reshape(-1, len(HORIZONS), 2, 2)


def gauss_paths(states, slopes, dt, substeps):
    """Interpolate reference states to the two Magnus nodes of each substep."""
    resolution = (len(states) - 1) // 10
    times = (np.arange(10 * substeps)[:, None] + .5 + np.sqrt(3) / 6 * np.array([-1., 1.]))
    index = times.ravel() * resolution / substeps
    left = index.astype(int)
    s = (index - left)[:, None, None]
    h = dt / resolution
    return ((2 * s**3 - 3 * s**2 + 1) * states[left]
            + (s**3 - 2 * s**2 + s) * h * slopes[left]
            + (-2 * s**3 + 3 * s**2) * states[left + 1]
            + (s**3 - s**2) * h * slopes[left + 1])


def magnus(model, path, dt, substeps):
    count = path.shape[1]
    h = dt / substeps
    matrices = model(path.reshape(-1, 2)).reshape(10 * substeps, 2, count, 2, 2)
    early, late = matrices[:, 0], matrices[:, 1]
    generator = h * (early + late) / 2 + np.sqrt(3) * h**2 * (late @ early - early @ late) / 12
    factors = expm2(generator.reshape(-1, 2, 2)).reshape(early.shape)
    phi = np.broadcast_to(np.eye(2), (count, 2, 2)).copy()
    endpoints = []
    for index, factor in enumerate(factors, 1):
        phi = factor @ phi
        if index in {lead * substeps for lead in HORIZONS}:
            endpoints.append(phi)
    return np.stack(endpoints, axis=1)


def gelu_with_derivative(x):
    c = np.sqrt(2 / np.pi)
    t = np.tanh(c * (x + .044715 * x**3))
    value = .5 * x * (1 + t)
    derivative = .5 * (1 + t) + .5 * x * (1 - t*t) * c * (1 + 3 * .044715 * x*x)
    return value, derivative


def load_spin(folder):
    config = json.loads((folder / "config.json").read_text())
    assert config["seed"] == 42 and config["scheduler"]["name"] == "none"
    scaling = config["scaling"]
    minimum, scale, rate_scale = (np.asarray(scaling[key]) for key in ("yMin", "yScale", "ytScale"))
    weight_path = folder / "best_params.npz"
    with np.load(weight_path, allow_pickle=False) as params:
        w1, b1 = params["layer1_kernel"], params["layer1_bias"]
        w2, b2 = params["layer2_kernel"], params["layer2_bias"]
        w3 = params["layer3_kernel"]

    def predict(states):
        result = np.empty((len(states), 2, 2))
        for start in range(0, len(states), 512):
            batch = (states[start:start + 512] - minimum) / scale
            hidden, d1 = gelu_with_derivative(batch @ w1 + b1)
            _, d2 = gelu_with_derivative(hidden @ w2 + b2)
            adjoint = w3.T[None] * d2[:, None, :]
            adjoint = (adjoint.reshape(-1, w2.shape[1]) @ w2.T).reshape(len(batch), 2, -1)
            jacobian = (adjoint * d1[:, None, :]) @ w1.T
            result[start:start + len(batch)] = jacobian * (rate_scale[:, None] / scale[None, :])
        return result

    with np.load(folder / "predictions.npz", allow_pickle=False) as saved:
        restored = predict(saved["jacobian_states"])
        stored = saved["jacobian_pred"]
        np.testing.assert_allclose(restored, stored, rtol=2e-10, atol=2e-10)
        parity_error = float(np.max(abs(restored - stored)))
    metrics = json.loads((folder / "metrics.json").read_text())
    history = read_csv(folder / "history.csv")
    best = next(row for row in history if int(row["step"]) == metrics["best_step"])
    return predict, dict(best_step=metrics["best_step"], best_elapsed_seconds=float(best["elapsed_seconds"]),
                         last_elapsed_seconds=float(history[-1]["elapsed_seconds"]),
                         jacobian_parity_max_error=parity_error,
                         dataset_sha256=config["data_sha256"],
                         checkpoint_sha256=hashlib.sha256(weight_path.read_bytes()).hexdigest())


def network(folder):
    if folder.name=='SPIN-Stage1': return load_spin(folder)[0]
    cfg=json.loads((folder/'config.json').read_text())
    keys={'TS-JODE':'output_row_scale','sJODE':'range'}
    scale=np.asarray(cfg['scaling'][keys[folder.name]]) if folder.name in keys else np.ones(2)
    flat=np.load(folder/'best_params.npz')['theta']
    layers=[];p=0
    for u,v in [(2,512),(512,512),(512,4)]:
        layers.append((flat[p:p+u*v].reshape(u,v),flat[p+u*v:p+u*v+v]))
        p+=u*v+v
    assert p==len(flat)
    def predict(states):
        out=[]
        for start in range(0,len(states),1024):
            x=states[start:start+1024]
            for W,b in layers[:-1]:
                x=x@W+b
                x*=expit(x)
            W,b=layers[-1];out.append((x@W+b).reshape(-1,2,2)*scale[:,None])
        return np.concatenate(out)
    return predict

def labels(z,scale,th):
    x,y=z.T
    speed=np.hypot((x-x**3/3-y)/(.01*scale[0]),(x+.5)/scale[1])
    return np.select([abs(1-x*x)<=.2,speed<=th[0],speed>=th[1]],['fold','gradual','rapid'],'transition')

def compute(root,dest):
    p=np.load(I/'phase_starts.npz')
    z,anchor,D,dt=p['states'],p['anchors'],p['scale'],float(p['dt'])
    data=np.load(root/'fhn_noise00/data/fhn_noise_00.npz')
    np.testing.assert_allclose(z[:192],data['clean_values'][data['test_ids']][tuple(anchor[:192].T)])
    np.testing.assert_allclose(p['fresh_initials'],np.random.default_rng(20261130).normal(0,.2,(8,2)))
    np.testing.assert_allclose(D,np.ptp(data['clean_values'][data['train_ids']],axis=(0,1)))
    factor=D[None,:]/D[:,None]; mask,V=modes(true_jacobian(z),z,factor)
    tr=anchor[:,0]; group=np.repeat(['original','unused'],192)
    tag=labels(z,D,json.loads((I/'classifier.json').read_text())['thresholds'])
    for i in range(16):
        assert set(np.unique(tag[i*24:(i+1)*24],return_counts=True)[1])=={6}
    assert (mask[:192].sum(),mask[192:].sum())==(67,69)
    x,dx,truth=reference_grid(z,dt)
    refmax=np.max(abs(truth-p['reference']))
    print('Maximum RK4 versus saved reference difference',refmax,flush=True)
    np.testing.assert_allclose(truth,p['reference'],rtol=1e-7,atol=1e-7)
    # Keep the original archive's endpoints for consistency.
    truth[:192]=p['reference'][:192]
    flags=np.any(abs(1-x[:,:,0]**2)<=.2,axis=0)
    strata=[]
    for c in ('original','unused'):
        for r in ['gradual','rapid','transition','fold']:
            a=(group==c)&(tag==r)
            strata.append(dict(cohort=c,regime=r,total=a.sum(),eligible=(a&mask).sum(),
                               visits=(a&flags).sum(),eligible_visits=(a&flags&mask).sum()))
    save(dest/'regimes.csv',strata)
    z,truth,V,tr,group,flags=[v[mask] for v in [z,truth,V,tr,group,flags]]
    x,dx=x[:,mask],dx[:,mask]
    ref=np.linalg.norm((truth*factor)@V[:,None],axis=2)
    control={(int(r['noise_percent']),r['model'],r['cohort'],int(r['horizon_dt']),r['direction']):r
             for r in read_csv(I/'directional_reference.csv')}
    assert len(control)==120
    results=[];checks=[]
    for noise in (0,5):
        base=root/f'fhn_noise{noise:02d}'
        for item in read_csv(base/'results/green_fast_slow.csv'):
            key=noise,item['model'],item['cohort'],int(item['horizon_dt']),item['direction']
            assert abs(float(item['abs_error'])-float(control[key]['abs_error']))<1e-12
        for m in ['JODE','sJODE','gJODE','TS-JODE','SPIN Stage 1']:
            folder=base/('SPIN-Stage1' if m.startswith('SPIN') else m)
            J=network(folder);P=np.load(folder/'predictions.npz')
            parity=np.max(abs(J(P['jacobian_states'])-P['jacobian_pred']))
            assert parity<1e-8,(m,parity)
            n=int(control[noise,m,'original',1,'fast']['substeps'])
            def calc(k): return magnus(J,gauss_paths(x,dx,dt,k),dt,k)
            coarse=calc(n//2);fine=calc(n)
            change=np.linalg.norm((fine-coarse)*factor,axis=(-2,-1))/np.maximum(1.,np.linalg.norm(fine*factor,axis=(-2,-1)))
            error=np.linalg.norm(((fine-truth)*factor)@V[:,None],axis=2)
            pr=np.linalg.norm((fine*factor)@V[:,None],axis=2)
            ecoarse=np.linalg.norm(((coarse-truth)*factor)@V[:,None],axis=2)
            diffs=[]
            for c in ('original','unused'):
                sel=group==c
                def mean(v): return np.mean([v[sel&(tr==i)].mean() for i in range(8)])
                for j,h in enumerate(HORIZONS):
                    for k,d in enumerate(['slow','fast']):
                        val=mean(error[:,j,k]);prev=float(control[noise,m,c,h,d]['abs_error'])
                        diffs.append(abs(val-prev))
                        results.append(dict(noise=noise,model=m,cohort=c,step=h,direction=d,n=sel.sum(),
                                  error=val,mean_true=mean(ref[:,j,k]),mean_pred=mean(pr[:,j,k]),
                                  grid_change=abs(val-mean(ecoarse[:,j,k])),reference_gap=abs(val-prev)))
            print(noise,m,'steps',n,'max parity / grid / score delta',parity,change.max(),max(diffs),flush=True)
            checks.append(dict(noise=noise,model=m,substeps=n,max_saved_J_gap=parity,max_scaled_grid_change=change.max(),
                               max_score_gap=max(diffs),reference_max_gap=refmax))
            save(dest/'directions.csv',results);save(dest/'refinement.csv',checks)
    assert max(c['max_score_gap'] for c in checks)<1e-6
if __name__=='__main__':
    dest=Path(sys.argv[2]) if len(sys.argv)>2 else I
    dest.mkdir(exist_ok=True,parents=True)
    compute(Path(sys.argv[1]).resolve(),dest)
