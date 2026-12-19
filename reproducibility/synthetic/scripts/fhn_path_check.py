"""Separate midpoint convergence from the effect of interpolating a stiff path.
Hold the 24 starting states and physical pooled metric fixed. The dense variant
evaluates all learned fields at clean intermediate states, independently of the
saved-grid protocol. Small matrix products use an analytical 2x2 exponential.
"""
from fhn_modes import *
from scipy.integrate import solve_ivp
K=tuple(range(1,201))
def size(A):return np.linalg.norm(A.reshape(len(A),-1),axis=1)
def collect(A,B):
    # Each row contains one horizon. Pool all origins, both columns, both rows.
    return np.column_stack((100*size(A-B)/size(B),size(A)/np.sqrt(24),size(B)/np.sqrt(24),size(A-B)/np.sqrt(24)))
def ordered(M):
    out=np.tile(np.eye(2),(24,1,1)); values=[]
    for j,m in enumerate(M,1):
        out=m@out
        if j in K: values.append(out.copy())
    return np.array(values)
def product(g):
    # Reduce the substep dimension in pairs. Later factors multiply on the left.
    while g.shape[1]>1: g=g[:,1::2]@g[:,::2]
    return g[:,0]
def linear(paths,n,dt):
    theta=((np.arange(n)+.5)/n)[None,:,None,None,None]
    mats=(1-theta)*paths[:-1,None]+theta*paths[1:,None]
    return ordered(product(expm2((mats*dt/n).reshape(-1,2,2)).reshape(mats.shape)))
def path(arr):return np.stack([s[i:i+201] for s in arr.reshape(8,1201,2,2) for i in (100,500,900)],axis=1)
def dense_grid(z,dt):
    g=np.column_stack((z,np.tile(np.eye(2).ravel(),(24,1)))).ravel()
    f=lambda t,y:augmented_rhs(y.reshape(-1,6)).ravel()
    sol=solve_ivp(f,(0,200*dt),g,method='DOP853',rtol=2e-11,atol=2e-13,dense_output=True,max_step=dt/4)
    assert sol.success
    truth=sol.sol(np.array(K)*dt).T.reshape(len(K),24,6)[:,:,2:].reshape(-1,24,2,2)
    return sol,truth
def nodes(sol,n,dt):
    t=((np.arange(200*n)[:,None]+.5+np.array([-1,1])*np.sqrt(3)/6)*dt/n).ravel()
    return sol.sol(t).T.reshape(-1,24,6)[:,:,:2].copy()
def dense(J,X,n,dt):
    h=dt/n
    a,b=J(X.reshape(-1,2)).reshape(200,n,2,24,2,2).transpose(2,0,1,3,4,5)
    g=h*(a+b)/2+np.sqrt(3)*h*h*(b@a-a@b)/12
    return ordered(product(expm2(g.reshape(-1,2,2)).reshape(g.shape)))
def run(root,dest):
    p=np.load(root/'fhn_noise05/gJODE/predictions.npz')
    z=np.stack([s[i] for s in p['jacobian_states'].reshape(8,1201,2) for i in (100,500,900)])
    t=path(p['jacobian_true']);a=path(p['jacobian_pred']);dt=25.6/1200
    sol,truth=dense_grid(z,dt)
    rows=[];control=read_csv(I/'swap_reference.csv')
    for n in (32,64):
        reference=linear(t,n,dt)
        for case,r in [('learned_both',None),('true_dx_dt_row',0),('true_dy_dt_row',1),('reference_vs_dense',-1)]:
            y=a.copy()
            if r in (0,1): y[:,:,r,:]=t[:,:,r,:]
            res=collect(linear(y,n,dt),reference) if r!=-1 else collect(reference,truth)
            for h,(rel,pred,ref,abs_err) in zip(K,res):
                rows.append(dict(case=case,n=n,step=h,relative_percent=rel,pred_rms=pred,true_rms=ref,error_rms=abs_err))
                for q in control:
                    if n==32 and q['case']==case and int(q['horizon_steps'])==h:
                        np.testing.assert_allclose(rel,float(q['relative_green_percent']),rtol=1e-9)
        save(dest/'swaps.csv',rows)
    # Refine direct evaluation for the same discrete origins.
    nodeset={k:nodes(sol,k,dt) for k in (32,64)}
    rows=[]
    for noise in (0,5):
        for m in (['gJODE','TS-JODE','JODE','sJODE','SPIN-Stage1'] + (['true_dx_dt_row','true_dy_dt_row'] if noise else [])):
            if m.startswith('true_'):
                g=network(root/'fhn_noise05/gJODE')
                r=0 if m=='true_dx_dt_row' else 1
                def J(x):
                    out=g(x);out[:,r,:]=true_jacobian(x)[:,r,:];return out
            else:
                J=network(root/f'fhn_noise{noise:02d}'/m)
            coarse,fine=(dense(J,nodeset[k],k,dt) for k in (32,64))
            a,b=collect(coarse,truth),collect(fine,truth)
            for i,h in enumerate(K):
                rows.append(dict(noise=noise,model=m,step=h,coarse_pct=a[i,0],fine_pct=b[i,0],pred_rms=b[i,1],
                                 true_rms=b[i,2],error_rms=b[i,3],grid_pp=abs(a[i,0]-b[i,0])))
            print(noise,m,'dense percentages',b[[0,4,9,19,49,99,167,199],0].round(3),'max scaled change',np.max(abs(a[:,0]-b[:,0])/np.maximum(100,b[:,0])),flush=True)
            save(dest/'dense_paths.csv',rows)
if __name__=='__main__':
    dest=Path(sys.argv[2]) if len(sys.argv)>2 else I
    dest.mkdir(parents=True,exist_ok=True)
    run(Path(sys.argv[1]),dest)
