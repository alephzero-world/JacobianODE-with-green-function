# FHN 0% TS-JODE seed 42

FHN 0% 데이터에서 공간·시간 출력 스케일 $DT^{-1}$을 적용한 TS-JODE를 A100 PCIe 40GB에서 60분 학습했다. 35,668회 업데이트했으며 validation clean MSE가 가장 낮은 33,930회 가중치를 평가했다.

| 지표 | TS-JODE |
|---|---:|
| 테스트 10-step window MSE | 0.00161142 |
| 테스트 100-step rollout MSE | 0.20399121 |
| 테스트 Jacobian 상대 Frobenius 오차 | 44.7012% |
| Green 10-step pooled 상대오차 | 81.7549% |

원본 데이터 SHA-256은 4051f680e5fd82f5552f8c1c20ebad3773992f768717e157326bf328dbaca7e2이며 기존 FHN 0% JODE·sJODE·gJODE·SPIN 실행과 일치한다. 테스트 window, rollout 상태, 평가 지점과 참 Jacobian이 기존 sJODE의 저장 배열과 정확히 일치함을 확인했다. 두 JacobianODE 학습의 손실, RK4 세분화, 학습 시간 예산도 일치한다.

초기화 방식은 차이가 있다. 기존 sJODE 실행은 원시 네트워크 파라미터를 standard로 초기화했고, TS-JODE는 마지막 층에 역배율을 적용하는 match-physical 초기화를 사용했다. 따라서 두 결과의 차이에는 시간 스케일과 초기화 방식이 함께 반영된다.

$T$는 학습용 26개 전체 궤적의 변수별 시간 평균이다. 반사 DFT로 각 궤적의 RMS 변화속도를 구하고 해당 궤적의 범위를 나눴다. 값은 $T=\operatorname{diag}(0.2714777665,0.9775255690)$이고, 전체 훈련 범위 $D=\operatorname{diag}(4.0256185025,1.5064899727)$다. Jacobian 출력 행 배율 $DT^{-1}$은 (14.8285384623, 1.5411259005)다. 원본 26개 궤적별 시간과 산출 과정은 [scaling.json](runs/TS-JODE/scaling.json)에 있다.

Green 상대오차는 8개 테스트 궤적의 공통 인덱스 100·500·900에서 예측 및 참 Jacobian을 선형 보간하고, 관측 간격당 32회 중점 행렬지수로 적분했다. 24개 시작점의 물리 좌표 Green 행렬에 대해 pooled Frobenius 상대오차를 구했다.

| step | 1 | 5 | 10 | 20 | 50 | 100 | 200 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 상대오차 % | 10.56 | 4.33 | 81.75 | 11.86 | 17.37 | 63.75 | 76.03 |

- [실행 설정](runs/TS-JODE/config.json) · [성능 지표](runs/TS-JODE/metrics.json) · [학습 이력](runs/TS-JODE/history.csv)
- [최적 가중치](runs/TS-JODE/best_params.npz) · [예측 및 참값](runs/TS-JODE/predictions.npz) · [학습 로그](runs/TS-JODE/training.log)
- [1–200 step Green 상대오차](green_fhn00_ts_jode.csv) · [기존 비교 분석 코드](../green/plot_green_relative_error.py)
- [TS-JODE 모델과 시간 스케일 계산 안내](https://github.com/leDecadent/Applied-mathematics/blob/522c33c/docs/sjode-portable.ko.md) · [실행 스크립트](RUN_MATCHED_SJODE.py)

seed 42 한 번의 실행이다. FHN 5%와 기본 Lorenz-96 TS-JODE는 별도 학습 중이다.
