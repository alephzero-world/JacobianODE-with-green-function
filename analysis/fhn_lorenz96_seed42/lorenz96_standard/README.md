# 기본 Lorenz-96 12D

무잡음, seed 42, 은닉층 512×512, 60분 학습 결과다. 데이터는 JacobianODE 논문의 Lorenz96Small 설정을 따라 로컬에서 재생성했다. 관측 간격은 0.01795218이고, 궤적 40개를 train 26개, validation 6개, test 8개로 나눴다. 세 JacobianODE 모델에는 논문 계열 학습 설정을 적용했고, SPIN은 v1.0.0 Stage 1 설정을 사용했다.

| 모델 | 원본 실행 | 테스트 window MSE | 100-step rollout MSE | Jacobian 상대오차 |
|---|---|---:|---:|---:|
| JODE | [설정과 평가 파일](runs/JODE) | 0.001734 | 0.8327 | 2.90% |
| sJODE | [설정과 평가 파일](runs/sJODE) | 0.014442 | 2.5269 | 9.25% |
| gJODE | [설정과 평가 파일](runs/gJODE) | **0.001464** | **0.5296** | **2.61%** |
| SPIN Stage 1 | [설정과 평가 파일](runs/SPIN) | 0.017403 | 2.8352 | 16.51% |

각 실행 폴더의 `predictions.npz`에는 테스트 상태, 참·예측 Jacobian, 상태 예측이 들어 있다. `jacobian_true`와 `jacobian_pred`는 궤적 우선순으로 저장했으며 배열을 `(8, 1200, 12, 12)`로 재구성할 수 있다. 네 실행의 설정에서 같은 데이터 SHA-256을 확인했다. [기준 데이터와 매니페스트](dataset)

Green 상대오차는 같은 테스트 궤적의 24개 시작점에서 계산했다. 시작 인덱스는 궤적별 100, 500, 900이며, 인접 Jacobian을 선형 보간하고 관측 간격당 중점 행렬지수법 32회로 전파했다. [네 모델 Green 상대오차](../green/green_relative_error_all_horizons.csv) · [세 JODE 모델의 기존 총에너지·절대오차 표](green_key_horizons_three_jode_models.csv)

NumPy, SciPy, Matplotlib를 사용할 수 있는 환경에서 `python analysis/fhn_lorenz96_seed42/green/plot_green_relative_error.py`를 실행하면 FHN 두 조건과 기본 Lorenz-96의 곡선을 다시 계산한다.
