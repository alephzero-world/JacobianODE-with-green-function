# FHN 0%·5% 잡음의 네 모델 비교

JODE, sJODE, gJODE, SPIN-ODE Stage 1을 seed 42에서 비교했다. [결과 표와 그래프](RESULTS.md) · [기본 지표 CSV](basic_metrics.csv) · [Green 지표 CSV](green_metrics.csv) · [실행별 원본 결과](runs)

## 학습 설정

| 모델 | 학습하고 적분하는 양 | 구현 |
|---|---|---|
| JODE | MLP가 예측한 Jacobian을 경로 적분해 벡터장을 복원한 뒤 상태를 적분 | Jacobian의 입력·출력 스케일링 없음 |
| sJODE | JODE와 같은 벡터장 복원 및 상태 적분 | 물리 좌표 입력과 행별 출력 스케일링 |
| gJODE | Jacobian으로 속도를 전파하는 연립계 $\dot x=v,\ \dot v=J_\theta(x)v$ 적분 | 물리 좌표 Jacobian, 초기 속도는 warm-up 관측에서 추정 |
| SPIN | Stage 1 MLP가 벡터장을 직접 예측하고 상태를 적분 | Kvaerno3, 고정 Adam 학습률 0.001, upstream SPIN-ODE v1.0.0 |

- 모든 모델은 512×512 은닉층, float64, 배치 16을 사용했다. 세 JODE 모델은 RK4 3/8 rule로 관측 간격당 8회 세분화했고, SPIN은 Kvaerno3 적응형 적분을 사용했다.
- FHN은 2차원 궤적 40개, 궤적당 1,201개 관측으로 구성한다. train/validation/test 분할은 26/6/8개다. 25개 관측 창에서 처음 15개를 warm-up에 쓰고 10개를 예측했다. 5% 조건의 독립 가우시안 관측 잡음 표준편차는 좌표당 약 0.05950이다. 양쪽 조건은 동일한 clean validation 및 test 정답을 사용했다. [데이터 매니페스트](code/experiments/exp05_fhn/datasets/paper_sampling/manifest.json)
- 각 실행에서 clean validation MSE가 가장 낮은 가중치를 평가했다. 일곱 실행은 60분 고정 예산을 사용했다. 무잡음 SPIN은 최대 90분과 patience 10을 설정한 기존 고정 학습률 실행이며, 58.37분 시점의 가중치를 선택했고 학습은 66.02분에 plateau로 종료했다. 동일 seed 한 번의 비교다. [실행별 선택 시점](RESULTS.md#학습과-체크포인트)

## 지표 정의

- **상태 MSE**는 물리 좌표에서 warm-up 이후 예측과 clean 참값의 제곱오차를 평균한다. 10-step은 테스트 창 384개에서, 100-step은 테스트 궤적 8개의 첫 warm-up에서 시작한 rollout으로 계산한다.
- **Jacobian 상대오차**는 clean 테스트 상태 9,608개에서 전체 $J_\theta-J$의 Frobenius norm을 전체 $J$의 norm으로 나눈 백분율이다.
- **Green 응답**은 clean 테스트 궤적 8개에서 각 관측 인덱스 100, 500, 900을 시작점으로 쓰고, 같은 궤적의 참·예측 Jacobian에 대해 각각 $\dot\Phi=J(x(t))\Phi,\ \Phi(0)=I$를 적분한다. 관측 간격은 $\Delta t=0.02133\ldots$이며, 인접 Jacobian을 선형 보간한 뒤 간격당 32개의 중점 행렬지수로 전파한다.
- **Green 총에너지**는 시작점마다 물리 좌표의 $\|\Phi(t)\|_F^2$를 시간 적분한 뒤 24개 값을 평균한다. **Green 상대오차**는 지정 horizon에서 물리 좌표 응답 차이의 pooled Frobenius norm을 참 응답의 pooled norm으로 나눈 백분율이다. **Green 절대오차**는 각 시작점에서 $D^{-1}(\hat\Phi-\Phi)D$의 Frobenius norm을 계산하고 평균한다. $D$의 대각 원소는 해당 잡음 조건의 train 관측 범위다. 따라서 절대오차는 조건별 좌표 척도를 반영한다. 두 조건을 같은 물리 좌표에서 볼 때는 상대오차와 총에너지를 사용한다.

100·200-step Green 값은 저장 Jacobian의 보간 경로에서 얻은 장시간 응답이다. 예측 상태가 아니라 참 궤적 위의 Jacobian을 사용하며, 큰 응답은 경로 샘플링에 민감할 수 있다.

## 재현

먼저 저장된 배열에서 지표와 그림을 다시 계산할 수 있다. 아래 명령은 NumPy, SciPy, Matplotlib이 설치된 Python에서 실행한다. 분석 스크립트는 데이터 해시, 참 상태와 참 Jacobian, 최적 validation step, 저장된 상태 MSE와 Jacobian 상대오차를 다시 검증한다.

~~~sh
cd analysis/fhn_seed42_four_models
python analyze.py
~~~

학습은 Linux, NVIDIA GPU, Python 3.11 또는 3.12를 사용한다. 아래 명령은 CUDA 13 환경 예시다. CUDA 12 환경은 설치 스크립트에 12를 넘긴다. 네 모델 중 하나와 0 또는 5를 지정하면 그 실행의 보관 설정을 읽는다. --check는 학습을 시작하기 전에 GPU에서 순전파와 gradient를 검증한다.

~~~sh
bash SETUP_FHN_GPU_PILOT.sh 13
python=code/.venv-gpu-pilot/bin/python
"$python" RUN_FHN_GPU_PILOT.py --model SPIN --noise 5 --plan
"$python" RUN_FHN_GPU_PILOT.py --model SPIN --noise 5 --check
"$python" RUN_FHN_GPU_PILOT.py --model SPIN --noise 5 --output reproduced/noise05/SPIN
~~~

시간 예산은 장치·부하에 따라 update 수가 달라질 수 있다. 표의 체크포인트를 그대로 분석하려면 보관된 best_params.npz와 predictions.npz를 사용한다.

## 실행 출처

- **JODE·sJODE·gJODE 0%·5%**의 원본 설정, 이력, 예측, 최적 가중치를 60분 실행 아카이브에서 모았다. [60분 분석 브랜치](https://github.com/leDecadent/Applied-mathematics/tree/ba935455805f5ea64dc757602f3bdee1905d08a4/analysis/overnight_60min_seed42_20261205)
- **SPIN 0%**는 GPU 비교의 고정 학습률 seed-42 실행이다. [무잡음 SPIN 기록](https://github.com/leDecadent/Applied-mathematics/tree/c93920bbb708683a7611030a33f15532e85dc62e/code/experiments/exp_gpu_pilot/reports/2026-11-22_all_models/spin_fixed_lr/seed-42)
- **SPIN 5%**는 60분 GPU 실행의 results/01_fhn_noise05_SPIN 아카이브에서 가져왔다. GPU 학습 코드는 배포 스냅샷에서 FHN 실행 경로를 추려 보관 설정을 읽도록 구성했다. [SPIN-ODE v1.0.0 소스](https://github.com/pvvq/SPIN-ODE/tree/3010e2b991df5ab92091855a2164af0f49b577fb)
