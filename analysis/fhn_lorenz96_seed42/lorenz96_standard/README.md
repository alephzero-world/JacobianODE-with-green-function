# 기본 Lorenz-96 12D

무잡음, seed 42, 은닉층 512×512, 60분 학습 결과다. 데이터는 JacobianODE 논문의 Lorenz96Small 설정을 따라 로컬에서 재생성했다. 관측 간격은 0.01795218이고, 궤적 40개를 train 26개, validation 6개, test 8개로 나눴다. 세 JacobianODE 모델에는 논문 계열 학습 설정을 적용했고, SPIN은 v1.0.0 Stage 1 설정을 사용했다.

| 모델 | 원본 실행 | 테스트 window MSE | 100-step rollout MSE | Jacobian 상대오차 |
|---|---|---:|---:|---:|
| JODE | [설정과 평가 파일](runs/JODE) | 0.001734 | 0.8327 | 2.90% |
| sJODE | [설정과 평가 파일](runs/sJODE) | 0.014442 | 2.5269 | 9.25% |
| gJODE | [설정과 평가 파일](runs/gJODE) | 0.001464 | 0.5296 | 2.61% |
| SPIN Stage 1 | [설정과 평가 파일](runs/SPIN) | 0.017403 | 2.8352 | 16.51% |
| TS-JODE | [설정과 평가 파일](runs/TS-JODE) | **0.000785** | **0.0813** | **1.54%** |

각 실행 폴더의 `predictions.npz`에는 테스트 상태, 참·예측 Jacobian, 상태 예측이 들어 있다. `jacobian_true`와 `jacobian_pred`는 궤적 우선순으로 저장했으며 배열을 `(8, 1200, 12, 12)`로 재구성할 수 있다. 다섯 실행의 설정에서 같은 데이터 SHA-256을 확인했다. [기준 데이터와 매니페스트](dataset)

Green 상대오차는 같은 테스트 궤적의 24개 시작점에서 계산했다. 시작 인덱스는 궤적별 100, 500, 900이며, 인접 Jacobian을 선형 보간하고 관측 간격당 중점 행렬지수법 32회로 전파했다. [네 모델 Green 상대오차](../green/green_relative_error_all_horizons.csv) · [세 JODE 모델의 기존 총에너지·절대오차 표](green_key_horizons_three_jode_models.csv)

NumPy, SciPy, Matplotlib를 사용할 수 있는 환경에서 `python analysis/fhn_lorenz96_seed42/green/plot_green_relative_error.py`를 실행하면 FHN 두 조건과 기본 Lorenz-96의 곡선을 다시 계산한다.

최종 다섯 모델 비교는 [1–200 step 그래프](../verified_green/green_lorenz96.png)와 [CSV](../green_all_horizons.csv)에 있다.

## 과거 7개 지점 비교

![Lorenz-96 Green relative error](green_ts_jode/green_relative_error_ts_jode.png)

[7개 시점 CSV](green_ts_jode/green_relative_error_ts_jode.csv) · [SVG](green_ts_jode/green_relative_error_ts_jode.svg) · [재현 코드](green_ts_jode/plot_green_ts_jode.py)

이 그래프는 공통 훈련 범위로 좌표를 정규화하고 시작점별 상대오차를 평균한다. 시작점과 집계 방식이 위 1–200 step pooled 물리 좌표 그래프와 다르다. 가로축은 계산된 7개 시점이며 연결선은 시각적 안내다.

TS-JODE는 match-physical 초기화를 적용했고 기존 sJODE에는 해당 초기화 보정이 없다. 이 비교에는 시간 스케일과 초기화의 효과가 함께 들어간다. $T$는 학습 궤적에서만 추정했고 결과는 [scaling.json](runs/TS-JODE/scaling.json)에 있다. 다중 시간척도 20× 데이터는 별도다.
