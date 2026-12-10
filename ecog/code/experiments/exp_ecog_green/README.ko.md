# REM interval 18 Green analysis

이 패키지는 GPU 학습 때 저장한 **물리 채널 좌표의 Jacobian** `physical_J`를 사용한다. PCA/latent 변환은 하지 않으며, 행렬의 행은 receiver channel (i), 열은 seed channel (j)이다. 따라서 unit perturbation (e_j)에 대한 반응은 

\[
\delta x(t)=\Phi(t,s)e_j,
\qquad
\dot\Phi(t,s)=J(t)\Phi(t,s),\quad \Phi(s,s)=I
\]

로 계산한다. 별도 입력·출력 변환이 없으므로 (B=I, Dh=I)이다.

## 기본 입력

- interval: `analysis/ecog_intervals/REM_interval18`
- split: test, 즉 REM interval 18의 epoch 5
- 모델: seed 42 JODE와 sJODE
- 8개의 0.5초 window를 원래 순서대로 연결하여 4초 (J(t))를 구성
- sampling interval: 저장된 time axis에서 읽으며 현재 `dt=0.004 s`

## 기본 hyperparameter

모든 값은 `configs/rem_interval18.json`에서 바꿀 수 있다.

| 설정 | 기본값 | 의미와 조절 효과 |
|---|---:|---|
| `input.split` | `test` | `val` 또는 `test`. 모델 선택에 쓰인 validation보다 held-out test가 기본이다. |
| `horizon_seconds` | 0.2 | Green response 적분 길이. 현재 학습의 free-prediction horizon과 맞췄다. 0.1/0.2/0.5초 sensitivity 분석 가능. |
| `start_stride_seconds` | 0.1 | 시작 시각 (s) 간격. 작을수록 표본과 계산량이 늘지만 서로 독립인 표본은 아니다. |
| `boundary_margin_seconds` | 0.05 | 4초 epoch의 양 끝에서 제외할 margin. |
| `window_boundary_exclusion_seconds` | 0.0 | 내부 0.5초 window 경계 주변의 시작/종료 시각을 제외하는 폭. 직접 계산된 (J(x))에는 보통 0으로 둔다. |
| `integrator` | `expm_midpoint` | 각 4ms step에서 midpoint (J)의 matrix exponential 사용. 대안은 `rk4_linear`. |
| `perturbation_amplitude` | 1.0 | 채널 좌표에서 unit voltage perturbation. energy는 이 값의 제곱에 비례한다. |
| `aggregate` | `median` | 여러 시작점의 16×16 matrix를 `median` 또는 `mean`으로 요약. |
| `epsilon` | 1e-15 | 0 나눗셈과 log 안정화. |

기본 horizon 0.2초는 모델의 검증된 rollout 범위와 일치하기 때문에 1차 분석에 권장한다. 0.5초 이상은 계산은 가능하지만 모델 검증 범위를 벗어난다는 사실을 함께 보고해야 한다.

## 계산되는 metric

각 start (s), receiver (i), seed (j)에 대해:

\[
E_{i\leftarrow j}(s;H)=\int_0^H |\Phi_{ij}(s+\tau,s)|^2d\tau
\]

- total response energy: `sum_i E[i,j]`
- off-diagonal spread (P_j): `sum_{i != j} E[i,j]`
- energy ratio (p_{i|j}): off-diagonal energy를 (P_j)로 정규화
- effective channel count (N_eff=exp(-sum p log p)`
- energy-weighted physical distance: 좌표 CSV가 있을 때만 계산
- Frozen-J: `expm(J(s) * tau)`와 동일 metric
- Frozen-J error: 시변 (Phi)에 대한 상대 Frobenius error

단일 REM interval 안의 start point들은 독립 표본이 아니므로 이 코드는 기술통계와 시각화만 수행한다. bout-level confidence interval이나 H1 상태 비교 검정은 여러 interval을 묶는 후속 단계에서 수행해야 한다.

이 runner는 REM interval 18을 이용한 H1-style 전파 지표 검증용이다. PDF의 H2 slow-wave phase filtering, Hilbert phase binning, phase regression은 NREM 전용 후속 분석이므로 여기에는 포함하지 않는다.

## 전극 좌표

저장소에 실제 전극 좌표가 없으므로 기본 config의 `coordinates.csv_path`는 `null`이다. 이 경우 평균 전파거리만 `NaN`이고 나머지 metric은 모두 계산된다. 실제 좌표를 얻으면 다음 CSV를 만든다.

```csv
channel,x,y,z
7,0.0,0.0,0.0
14,1.2,0.1,0.0
```

16개 원래 channel 번호가 모두 있어야 한다. 2D 좌표이면 `z` 열을 생략한다. config에서 경로를 지정하고 누락을 오류로 만들려면:

```json
"coordinates": {
  "csv_path": "data/electrode_coordinates.csv",
  "required": true
}
```

## 실행 명령

현재 요청에 따라 아직 실제 분석은 실행하지 않았다. 나중에 저장소 루트에서 CPU로 실행한다.

```powershell
python RUN_ECOG_GREEN.py
```

전체 26개 interval을 별도 폴더에 순차 계산하려면 먼저 목록만 확인한 뒤 실행한다.

```powershell
python RUN_ECOG_GREEN_ALL.py --dry-run
python RUN_ECOG_GREEN_ALL.py
```

기본 출력은 `analysis/ecog_green_all/<INTERVAL>/`이다. 완료된 interval은 재실행 시 자동으로 건너뛴다.

별도 config/output을 쓰려면:

```powershell
python RUN_ECOG_GREEN.py `
  --config code/experiments/exp_ecog_green/configs/rem_interval18.json `
  --output analysis/ecog_green_REM_interval18_H020
```

출력 폴더가 이미 있으면 덮어쓰지 않고 중단한다.

## 산출물

모델별 `jode/`, `sjode/` 아래에:

- `transition_matrix.csv`: start별 (Phi(s+H,s))의 aggregate, 16×16
- `transition_delta_matrix.csv`: identity를 뺀 `Phi(H)-I`; 작은 off-diagonal 효과 확인용
- `transition_matrix_frozen.csv`: Frozen-J aggregate
- `energy_matrix.csv`: aggregate (E_{i\leftarrow j}), 16×16
- `metrics_by_start_seed.csv`: 모든 start×seed의 energy, spread, ratio-derived `N_eff`, distance
- `energy_ratio_by_start_pair.csv`: 모든 start×receiver×seed의 (E_{i\leftarrow j})와 (p_{i|j})
- `green_results.npz`: 전체 시변/Frozen (Phi), energy, ratio, seed metric
- `summary.json`: input hash, start 수, Frozen-J error와 provenance
- `transition_and_energy.png`: 원래 transition, identity 제거 transition, off-diagonal energy heatmap
- `seed_metrics.png`: seed별 metric 분포
- `response_timecourses.png`: seed별 response norm 시간곡선
- `frozen_j_error.png`: Frozen-J 근사 오차

상위 폴더에는 두 모델의 seed metric 비교 그림과 전체 summary/config가 저장된다.
