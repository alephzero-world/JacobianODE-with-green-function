"""Explicit method-level comparisons with finite counts and paired seed rows."""
import csv
import numpy as np
from .common import ARMS,SEEDS,write

METRICS=('window_free_mse','jacobian_relative_frobenius_error','vector_field_anchor_mse','rollout_free_mse')
LABELS={'jacobianode':'JacobianODE · 2×64 SiLU','stiff_neuralode':'Stiff Neural ODE · 6×29 GELU'}


def summarize(rows,seeds):
    result={}
    for arm in ARMS:
        selected=[r for r in rows if r['arm']==arm];group=dict(planned=len(seeds),completed=len(selected),
            finite_rollouts=sum(r['rollout_status']=='finite' for r in selected))
        for key in METRICS:
            values=[r[key] for r in selected if r.get(key) is not None and np.isfinite(r[key])]
            group[key]=dict(mean=float(np.mean(values)) if values else None,
                std=float(np.std(values,ddof=1)) if len(values)>1 else None,
                median=float(np.median(values)) if values else None,finite_count=len(values))
        result[arm]=group
    return result


def save_report(output,cfg,rows,failures):
    summary=summarize(rows,cfg['model_seeds']);expected=len(cfg['arms'])*len(cfg['model_seeds'])
    complete=len(rows)==expected and not failures
    paired={}
    a={r['model_seed']:r for r in rows if r['arm']=='jacobianode'}
    b={r['model_seed']:r for r in rows if r['arm']=='stiff_neuralode'}
    for key in METRICS:
        pairs=[(a[s][key],b[s][key]) for s in a.keys()&b.keys() if a[s].get(key) is not None and b[s].get(key) is not None]
        paired[key]=dict(finite_pairs=len(pairs),stiff_neuralode_lower=sum(y<x for x,y in pairs),
            jacobianode_lower=sum(x<y for x,y in pairs),ties=sum(x==y for x,y in pairs))
    payload=dict(status='completed' if complete else 'completed_with_failures',comparison_complete=complete,
        full_five_seed_comparison=complete and cfg['model_seeds']==SEEDS and tuple(cfg['arms'])==ARMS,
        runs=rows,summary=summary,paired=paired,failures=failures,
        comparison_scope='method-specific architectures and training at similar model sizes on the same FHN data')
    write(output/'metrics.json',payload)
    with (output/'comparison.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['arm','model_seed','parameters','reused_training','new_optimizer_updates',*METRICS,'rollout_status','optimizer_steps','stop_reason'],extrasaction='ignore')
        writer.writeheader();writer.writerows(rows)
    def fmt(value):
        if value['mean'] is None:return '미완료/비유한'
        return f"{value['mean']:.7g}"+(f" ± {value['std']:.3g}" if value['std'] is not None else '')+f" ({value['finite_count']}/{len(cfg['model_seeds'])})"
    lines=['# V13 — FHN에서 JacobianODE와 Stiff Neural ODE 비교','',f"상태: **{payload['status']}**.",'',
        '| 방법 | 짧은 MSE | 상대 Jacobian 오차 | 기준 변화율 MSE | 긴 예측 MSE |','|---|---|---|---|---|']
    for arm in ARMS:lines.append('| '+LABELS[arm]+' | '+' | '.join(fmt(summary[arm][k]) for k in METRICS)+' |')
    lines+=['','평균 ± 표본 표준편차, 괄호는 유한한 값 수/계획 수다. 낮을수록 좋다. 실패는 별도로 읽는다.','',
        '- JacobianODE: 2층×64 SiLU, 4,612개, 원래 MSE+0.01 loop loss, 720 updates teacher forcing 감소.',
        '- Stiff Neural ODE: 6층×29 GELU, 4,497개, D/T 출력 scaling·정규화 MAE, 실제 Julia 강성용 solver와 Interpolating Adjoint.',
        '- 두 방법은 고유 구조·학습률·loss·solver를 유지한다. 이번 구성에서의 방법 전체 비교이며 한 요소의 인과효과를 분리한 실험은 아니다.',
        '- JODE는 관측 spline 구간별 Gauss 16점과 미래/loop 선분 Gauss 24점을 사용한 수치 보강 실행이다. 기존 사다리꼴 설정의 가중치로 이어 학습하지 않았다.',
        '- Stiff Neural ODE는 동일한 모델·solver·학습 알고리즘과 설정을 확인한 완료 모델만 참조 재사용할 수 있다. 새 optimizer update는 없으며 원본 checkpoint·history·검증·source snapshot을 함께 보관한다. 표의 reused_training을 확인한다.',
        '- Julia 원 ROBER 코드와 같은 실험의 재현이 아니라 논문 기반 FHN 적용이다. 넓힌 폭과 보간 기반 adjoint 등의 적응을 기록했다.',
        '- 데이터·예측 길이·seed·평가 단위가 같다. 모든 새 학습과 train/validation gate 완료 후 test를 평가했다.',
        '- 기존 test 궤적은 이전 실험에서 확인한 데이터다. 한 FHN 설정에서의 탐색적 결과이며 다른 epsilon·실제 신경 데이터의 우위를 보장하지 않는다.',
        '- 다른 backend와 최적화 설정을 사용하므로 시간 차이를 수학적 표현 방식 하나에 귀속하지 않는다. Julia 초기 compilation 시간은 별도 기록한다.','',
        '![주요 오차 비교](comparison.png)','', '![고정 seed 42의 긴 예측](seed42_rollout.png)','',
        '![같은 Jacobian 구간의 5개 seed 평균](jacobian_entries.png)']
    if not payload['full_five_seed_comparison']:lines+=['','**5개 seed 전체 비교가 아니다.**']
    (output/'README.ko.md').write_text('\n'.join(lines)+'\n')
    figures(output,cfg,rows,summary)
    return payload


def figures(output,cfg,rows,summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    for ax,key in zip(axes,(METRICS[0],METRICS[1],METRICS[3])):
        for index,arm in enumerate(ARMS):
            value=summary[arm][key]
            if value['mean'] is not None:ax.bar(index,value['mean'],yerr=value['std'] or 0,capsize=4)
        ax.set(xticks=[0,1],xticklabels=['JacobianODE','Stiff Neural ODE'],title=key)
    fig.savefig(output/'comparison.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,6),layout='constrained');truth_drawn=False
    for row in rows:
        if row['model_seed']!=42:continue
        with np.load(output/row['artifact_directory']/'predictions.npz') as z:
            time=np.arange(115)*cfg['dt']
            for case in range(2):
                for coord in range(2):
                    ax=axes[case,coord]
                    if not truth_drawn:ax.plot(time,z['rollout_true'][case,:,coord],'k--',label='Truth')
                    ax.plot(time,z['rollout_pred'][case,:,coord],label=row['arm'],alpha=.8)
                    ax.set(xlabel='Time',title=f"Trajectory {case+1}, {'xy'[coord]}")
            truth_drawn=True
    axes[0,0].legend();fig.savefig(output/'seed42_rollout.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained');truth=None
    for arm in ARMS:
        curves=[]
        for row in rows:
            if row['arm']!=arm:continue
            with np.load(output/row['artifact_directory']/'predictions.npz') as z:
                curves.append(z['jacobian_pred'][200:300]);truth=z['jacobian_true'][200:300].copy()
        if not curves:continue
        mean=np.mean(curves,axis=0);std=np.std(curves,axis=0,ddof=1) if len(curves)>1 else np.zeros_like(mean)
        t=np.arange(100)*cfg['dt']
        for i in range(2):
            for j in range(2):
                ax=axes[i,j];line=ax.plot(t,mean[:,i,j],label=arm)[0]
                ax.fill_between(t,mean[:,i,j]-std[:,i,j],mean[:,i,j]+std[:,i,j],color=line.get_color(),alpha=.15)
    if truth is not None:
        for i in range(2):
            for j in range(2):axes[i,j].plot(t,truth[:,i,j],'k--',label='Analytic');axes[i,j].set(title=f'J[{i+1},{j+1}]',xlabel='Window time')
    axes[0,0].legend();fig.savefig(output/'jacobian_entries.png',dpi=160);plt.close(fig)
