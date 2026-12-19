"""Vector figures for the MAS560 draft. Run with the included compact inputs."""
import csv,json
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
import numpy as np
from scipy.integrate import solve_ivp
P=Path(__file__).resolve().parents[1]; I=P/'inputs'; F=P/'figures'; F.mkdir(exist_ok=True)
mpl.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','font.size':8.3,
    'axes.titleweight':'bold','axes.titlesize':9,'axes.labelsize':8,'axes.linewidth':.6,
    'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#717989',
    'xtick.labelsize':7.5,'ytick.labelsize':7.5,'axes.axisbelow':True,'xtick.major.size':2.5,
    'ytick.major.size':2.5,'ytick.minor.visible':False,'legend.frameon':False,
    'text.color':'#182331','xtick.color':'#344350','ytick.color':'#344350','axes.labelcolor':'#25394a',
    'mathtext.fontset':'stix','axes.titlepad':5,'lines.linewidth':1.25})
def rows(name):
    with open(I/(name+'.csv'),encoding='utf-8-sig') as f:return list(csv.DictReader(f))
models=['JODE','sJODE','gJODE','SPIN','TS-JODE']
colors=['#225da4','#ce6a06','#00816c','#b42c47','#7333a3']
styles=['-','--','-','-.','-']
marks=['o','s','^','v','D']
def done(f,s):
    f.savefig(F/(s+'.pdf'),bbox_inches='tight',pad_inches=.035,metadata={'CreationDate':None})
    plt.close(f)
def grid(a,axis='y'):
    a.grid(axis=axis,color='#dce1e5',linewidth=.52)
def title(a,s):a.set_title(s,loc='left')
def legend(f,handles=None,y=1.05):
    if handles is None:handles=f.axes[0].get_legend_handles_labels()[0]
    f.legend(handles,models,ncol=5,loc='upper center',bbox_to_anchor=(.5,y),fontsize=8,columnspacing=1.35,handlelength=2,handletextpad=.5)
# FHN phase portrait from a clean test state and the analytic vector field.
meta = json.loads((I / "fhn_noise00/manifest.json").read_text())
geometry = json.loads((I / "fhn_geometry.json").read_text())
eps = meta["epsilon"]
f, a = plt.subplots(figsize=(5.15, 2.02))

def critical(x):
    return x - x**3 / 3

def fhn(_, z):
    x, y = z
    return [(critical(x) - y) / eps, x + meta["a"]]

duration = geometry["duration"]
orbit = solve_ivp(fhn, (0, duration), geometry["state"], method="DOP853",
                  t_eval=np.linspace(0, duration, 4001), rtol=2e-11, atol=2e-13,
                  max_step=meta["dt"] / 4)
if not orbit.success:
    raise RuntimeError(orbit.message)
lo, hi = np.sqrt([1 - 2 * np.sqrt(eps), 1 + 2 * np.sqrt(eps)])
for sign in (-1, 1):
    bounds = sorted((sign * lo, sign * hi))
    a.axvspan(*bounds, facecolor="#f8ead8", linewidth=0,
              label="Fold strip" if sign == 1 else None, zorder=0)
for i, (left, right) in enumerate(((-2.23, -1), (-1, 1), (1, 2.23))):
    u = np.linspace(left, right, 301)
    a.plot(u, critical(u), linestyle="--" if i == 1 else "-",
           color="#53616c", linewidth=1.06, label="$C_0$" if i == 0 else None)
a.plot(*orbit.y, color=colors[0], linewidth=1.36, label="Reference path")
a.scatter([-1, 1], [-2 / 3, 2 / 3], s=19, color=colors[1], zorder=4, label="Folds")
a.set(xlim=(-2.26, 2.26), ylim=(-.93, .93), xlabel="$x$", ylabel="$y$",
      xticks=[-2, -1, 0, 1, 2], yticks=[-.75, -.5, 0, .5, .75])
handles, labels = a.get_legend_handles_labels()
order = (2, 1, 3, 0)
a.legend([handles[i] for i in order], [labels[i] for i in order], loc="lower center",
         bbox_to_anchor=(.5, 1.04), ncol=4, columnspacing=1.4, handlelength=2.1)
done(f, "geometry")
# Grouped point ranges, consistent model order.
f,ax=plt.subplots(1,3,figsize=(6.5,1.23),gridspec_kw={'wspace':.22})
r=rows('rows')
for j,(a,key,t) in enumerate(zip(ax,['full','dx','dy'],['(a)  Full error (%)',r'(b)  $\dot{x}$ row RMSE',r'(c)  $\dot{y}$ row RMSE'])):
    for i,m in enumerate(models):
        vals=[float(v[key]) for v in r if v['model']==m]
        a.plot(vals,[i,i],lw=1.25,c=colors[i]);a.scatter(vals[0],i,c='white',edgecolor=colors[i],s=23,zorder=3)
        a.scatter(vals[1],i,s=22,color=colors[i],zorder=4)
    a.set(yticks=range(5),yticklabels=models if j==0 else [],ylim=(4.5,-.5))
    a.tick_params(axis='y',length=0);a.spines['left'].set_visible(False)
    if j==2:a.set(xscale='log',xticks=[.3,1,3,9],xticklabels=['0.3','1','3','9'],xlim=(.21,10.1))
    if j==0:a.set(xticks=[45,55,65,75,85],xlim=(41,86))
    if j==1:a.set(xticks=[70,90,110,130],xlim=(63,130))
    grid(a,'x');title(a,t)
done(f,'rows')
f,ax=plt.subplots(1,4,figsize=(6.52,1.28),gridspec_kw={'wspace':.16})
r=rows('directions')
for j,(a,noise,d) in enumerate(zip(ax,['0','0','5','5'],['fast','slow']*2)):
    samples = {v["model"].split()[0]: v for v in r
               if v["noise"] == noise and v["direction"] == d
               and v["step"] == "10" and v["cohort"] == "original"}
    vals = np.array([float(samples[m]["error"]) for m in models])
    gain = float(samples[models[0]]["mean_true"])
    extent = max(vals.max() * 1.53, gain * 1.12)
    a.set(xlim=(0,extent),yticks=range(5),yticklabels=models if j==0 else [],ylim=(4.55,-.58))
    a.axvline(gain, color="#3e4952", linewidth=.95, linestyle=(0,(3,2)), zorder=2)
    for i,v in enumerate(vals):
        a.hlines(i,0,v,color=colors[i],lw=1.15);a.scatter(v,i,c=colors[i],s=16,marker=marks[i])
        a.text(v+max(vals)*.074,i,format(v,'.4f'),va='center',fontsize=7.1,
               weight='bold' if v==min(vals) else 'normal',
               bbox={"facecolor":"white","edgecolor":"none","pad":.28})
    a.tick_params(axis='y',length=0);a.spines['left'].set_color('#bbc5cc')
    a.xaxis.set_major_locator(mt.MaxNLocator(3, steps=[1,2,2.5,5,10]))
    grid(a,'x');title(a,('Clean' if noise=='0' else '5% noise')+' · '+d)
done(f,'directional')
archived = {(q["benchmark"], q["model"], int(q["horizon_steps"])):
            float(q["green_relative_frobenius_error_percent"]) for q in rows("green_all_horizons")}
dense = {(f"FHN {q['noise']}%", "SPIN" if q["model"] == "SPIN-Stage1" else q["model"], int(q["step"])):
         float(q["fine_pct"]) for q in rows("dense_paths")}
benchmarks = list(dict.fromkeys(b for b, m, k in archived))

def horizon_panel(ax, scores, benchmark, heading, line_width):
    steps = range(1,201)
    for i, model in enumerate(models):
        series = [scores[benchmark,model,step] for step in steps]
        ax.semilogy(steps,series,c=colors[i],ls=styles[i],lw=line_width,label=model)
    ax.axhline(100,c="#39424c",lw=.7,ls=":",zorder=1)
    ax.set(xlim=(1,200),xticks=[1,50,100,150,200])
    ax.yaxis.set_minor_locator(mt.NullLocator())
    grid(ax)
    title(ax,heading)

f,axes=plt.subplots(2,2,figsize=(6.54,4.16),gridspec_kw={'hspace':.46,'wspace':.26})
headings = ["(a)  FHN · clean", "(b)  FHN · 5% noise",
            "(c)  Lorenz–96 · uniform rates", "(d)  Lorenz–96 · varying rates"]
for j, (a,b,heading) in enumerate(zip(axes.flat,benchmarks,headings)):
    horizon_panel(a,dense if j < 2 else archived,b,heading,.84 if j < 2 else 1.35)
    if j >= 2: a.set_xlabel("Horizon (steps)")
    if j % 2 == 0: a.set_ylabel("Relative error (%)")
    if j == 1: a.set_yticks([1e1,1e3,1e5])
legend(f,y=.998)
done(f,"horizons")

f,axes=plt.subplots(1,2,figsize=(6.54,1.84),gridspec_kw={"wspace":.26})
for a,b,heading in zip(axes,benchmarks[:2],headings[:2]):
    horizon_panel(a,archived,b,heading,.84)
    a.set_xlabel("Horizon (steps)")
axes[0].set_ylabel("Relative error (%)")
axes[1].set_yticks([1e1,1e3,1e5,1e7])
legend(f,y=1.17)
done(f,"archived_fhn")
# Noisy gJODE counterfactuals. Left and right show two different reconstructions.
f,axes=plt.subplots(1,2,figsize=(6.5,2.05),sharey=True,gridspec_kw={'wspace':.11})
for j,(a,rs) in enumerate(zip(axes,[rows('swaps'),rows('dense_paths')])):
    for k,(case,c,l,ls) in enumerate(zip(['learned_both','true_dx_dt_row','true_dy_dt_row'],[colors[2],colors[3],colors[0]],['Both learned',r'True $\dot{x}$ row',r'True $\dot{y}$ row'],['-','--','-'])):
        vals=([float(q['relative_percent']) for q in rs if q['case']==case and q['n']=='32'] if j==0 else
              [float(q['fine_pct']) for q in rs if q['model']==('gJODE' if k==0 else case) and q['noise']=='5'])
        assert len(vals)==200
        a.semilogy(np.arange(1,201),vals,c=c,ls=ls,lw=.92,label=l)
    a.axhline(100,ls=':',lw=.7,c='#687482');a.set(xlim=(1,200),xticks=[1,50,100,150,200],xlabel='Horizon (steps)',yticks=[1e1,1e3,1e5,1e7])
    a.yaxis.set_minor_locator(mt.NullLocator());grid(a);title(a,['(a)  Interpolated Jacobians','(b)  Direct field evaluation'][j])
axes[0].set_ylabel('Relative error (%)');f.legend(*axes[0].get_legend_handles_labels(),ncol=3,loc='upper center',bbox_to_anchor=(.5,1.19))
done(f,'replacement')
# Multiscale amplitude and alignment, calculated origin by origin.
r=rows('endpoint');f,ax=plt.subplots(1,2,figsize=(6.5,1.8),gridspec_kw={'wspace':.22})
for j,a in enumerate(ax):
    for i,m in enumerate(models):
        vals=[float(v[['pred_rms','median_cos'][j]]) for v in r if v['model']==m and v['step'] in ('100','200')]
        if j==0:vals=np.array(vals)/[float(v['true_rms']) for v in r if v['model']==m and v['step'] in ('100','200')]
        a.plot(vals,[i,i],color=colors[i]);a.scatter(vals[0],i,s=23,c='white',edgecolors=colors[i],zorder=4);a.scatter(vals[1],i,s=22,c=colors[i],zorder=3)
    a.set(yticks=range(5),yticklabels=models if j==0 else [],ylim=(4.55,-.65));a.tick_params(axis='y',length=0);a.spines['left'].set_visible(False)
    if j==0:
        a.set(xscale='log',xlim=(.01,3.5),xticks=[.01,.1,1,3],xticklabels=['0.01','0.1','1','3']);a.axvline(1,ls=':',c='#4b5261',lw=.8)
    else:a.set(xlim=(0,.71),xticks=[0,.2,.4,.6])
    grid(a,'x');title(a,['(a)  RMS norm ratio','(b)  Median matrix cosine'][j])
done(f,'endpoint')
