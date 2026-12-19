"""Generate numerical LaTeX table bodies. Column labels and units live in the text."""
from pathlib import Path
import csv, numpy as np
P=Path(__file__).resolve().parents[1]; I=P/'inputs'; T=P/'tables'; T.mkdir(exist_ok=True)
def read(name):
    with (I/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def table(name,lines):
    (T/(name+'.tex')).write_text('\n'.join(lines)+'\n')
def row(*cells):return ' & '.join(str(x) for x in cells)+r' \\'
def pair(v,fmt,best=False):
    s=format(v,fmt)
    return r'\textbf{'+s+'}' if best else s
def lookup(rows,**kw): 
    matches=[q for q in rows if all(q[k]==str(v) for k,v in kw.items())]
    assert len(matches)==1,(len(matches),kw)
    return matches[0]
M=['JODE','sJODE','gJODE','SPIN','TS-JODE']
basic=read('basic_metrics');B=list(dict.fromkeys(r['benchmark'] for r in basic))
green=read('green_all_horizons');G={(r['benchmark'],r['model'],int(r['horizon_steps'])):float(r['green_relative_frobenius_error_percent']) for r in green}
for kind in ['fhn','lorenz']:
    a=[];fmt=[]
    for b in (B[:2] if kind=='fhn' else B[2:]):
        vals=[]
        for m in M:
            x=lookup(basic,benchmark=b,model=m)
            v=[float(x[k]) for k in ['window_mse','rollout_mse','jacobian_relative_error_percent']]
            if kind=='fhn':
                q=lookup(read('rows'),model=m,noise=0 if b==B[0] else 5)
                v.extend([float(q['dx']),float(q['dy'])])
            else:v.extend([G[b,m,100],G[b,m,200]])
            vals.append(v)
        a.append(np.array(vals))
        fmt+=([('.6f' if b==B[0] else '.5f'),'.4f','.2f','.2f','.3f'] if kind=='fhn' else [('.6f' if b==B[2] else '.3f'),'.4f','.2f','.2f','.2f'])
    a=np.hstack(a)
    table(kind,[row(m,*[pair(v,f,v==best) for v,best,f in zip(line,a.min(0),fmt)]) for m,line in zip(M,a)])
def phase_table():
    r=read('directions');lines=[]
    for n in [0,5]:
        for c in ['original','unused']:
            if lines:lines.append(r'\midrule')
            for i,(h,d) in enumerate((h,d) for h in [1,5,10] for d in ['fast','slow']):
                v=[lookup(r,noise=n,model=m if m!='SPIN' else 'SPIN Stage 1',cohort=c,step=h,direction=d) for m in M]
                x=[float(a['error']) for a in v]
                lines.append(row((str(n)+r'\% '+('test' if c=='original' else 'unused')) if i==0 else '',h,d,format(float(v[0]['mean_true']),'.4f'),*[pair(y,'.4f',y==min(x)) for y in x]))
    table('directions',lines)
phase_table()
t=[]
for n in (0,5):
    if t:t.append(r'\midrule')
    for i,m in enumerate(M):
        z=lookup(read('rows'),model=m,noise=n)
        t.append(row((str(n)+r'\%') if i==0 else '',m,*[format(float(z[k]),'.3f' if k!='err_dx' else '.4f') for k in ('e11','e12','e21','e22','err_dx')]))
table('entries',t)
d=read('dense_paths');lines=[]
dense = {}
for n,b in zip([0,5],B):
    if lines:lines.append(r'\midrule')
    mat=np.array([[float(lookup(d,noise=n,model=m if m!='SPIN' else 'SPIN-Stage1',step=h)['fine_pct']) for h in range(1,201)] for m in M])
    for i,m in enumerate(M):
        vals=[v for h in (10,100,200) for v in (G[b,m,h],mat[i,h-1])]
        win=sum(G[b,m,h]==min(G[b,v,h] for v in M) for h in range(1,201))
        lines.append(row((str(n)+r'\%') if i==0 else '',m,*[format(v,',.1f') for v in vals],win,(mat.argmin(0)==i).sum()))
        for h in range(1,201):
            dense[b,m,h] = mat[i,h-1]
table('path',lines)
lines=[]
for j,b in enumerate(B):
    scores = dense if j < 2 else G
    if j:lines.append(r'\midrule')
    for i,m in enumerate(M):
        lines.append(row(['FHN 0\\%','FHN 5\\%','L96-U','L96-M'][j] if i==0 else '',m,
                         *[pair(scores[b,m,h],'.2f' if scores[b,m,h]<1000 else ',.0f',
                                scores[b,m,h]==min(scores[b,v,h] for v in M)) for h in (1,5,10,20,50,100,200)]))
table('key',lines)
lines=[]
for i in [100,200]:
    if lines:lines.append(r'\midrule')
    for j,m in enumerate(M):
        v=lookup(read('endpoint'),model=m,step=i)
        lines.append(row(i if j==0 else '',m,*[format(float(v[k]),fmt) for k,fmt in zip(['relative_pct','mae','pred_rms','median_ratio','median_cos','over_count','pooled_pct'],['.2f','.3f','.2f','.3f','.3f','.0f','.2f'])]))
table('endpoints',lines)
origin_groups = read("lorenz_origin_groups")
table("origin_groups", [
    row(m, *(format(float(lookup(origin_groups, model=m, step=h, group=g)["relative_pct"]), ".2f")
             for h in (100, 200) for g in ("initial", "later")))
    for m in M
])
lm=read('lorenz_modes')
vals=np.array([[float(lookup(lm,model=m,mode=k,horizon_steps=h)['pooled_relative_error_percent']) for h in (10,100,200) for k in ['fast','slow']] for m in M])
table('modes',[row(m,*[pair(x,'.2f',x==mi) for x,mi in zip(v,vals.min(0))]) for m,v in zip(M,vals)])
c=read('checkpoints')
table('checkpoints',[row(m,*[f"{q['selected_update']} / {q['final_update']}" for q in c if q['model']==m]) for m in M])
