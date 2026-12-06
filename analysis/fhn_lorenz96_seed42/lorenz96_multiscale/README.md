# 다중 시간척도 Lorenz-96 12D

채널별로 Lorenz-96 우변에 배율을 곱한 변형이다. 배율의 최대/최소 비는 30이고, 훈련 궤적의 자기상관이 처음으로 `1/e`까지 감소하는 시간으로 측정한 최대/최소 비는 **19.55:1**이다. 관측 간격은 0.001이며, 270개 관측 뒤 180 step을 예측한다. 무잡음, seed 42, 512×512 은닉층으로 네 모델을 각각 60분 학습했다. 모든 실행이 시간 제한에 도달해 종료했고 테스트 window와 rollout의 결과는 유한했다. [데이터 매니페스트](dataset_manifest.json)

- [원격 로그에서 확인한 네 모델의 기본 평가 지표와 학습 시간](metrics.csv)
- [7개 Green 시점의 상대오차·절대오차·끝 시점 제곱 Frobenius norm](green_metrics.csv)
- [7개 시점 분석 코드](analyze_green.py) · [1–200 step 재계산 코드](analyze_green_all_steps.py)

sJODE는 행별 출력 스케일링을 유지하고 마지막 층의 초기값에 역스케일을 적용했다. 동일 seed JODE와 비슷한 초기 물리 Jacobian을 갖게 해 학습 전 수치 검사 실패를 해결했다.

Green 응답은 참 테스트 궤적 8개에서 궤적당 3개의 공통 시작점을 정해, 선형 보간한 Jacobian을 RK4로 적분했다. 참·예측 상태전이행렬을 같은 clean 훈련 범위로 정규화했다. 상대오차는 시작점별 Frobenius 상대오차의 평균이고 절대오차는 원소별 MAE다. 표의 에너지 열은 끝 시점에서 정규화 행렬의 제곱 Frobenius norm을 시작점에 걸쳐 평균한 값이다. FHN에서 보고한 시간 적분 총에너지와 정의가 다르다.

기본 지표는 원격 `metrics.json` 출력에서, Green 수치는 원격 `green_metrics.json` 출력에서 유효숫자 최대 6자리로 옮겼다. 원격 원본은 Vast 인스턴스 61677174의 `/workspace/lorenz96-multiscale-20x-20261206/results/`에 있다. 하위 폴더 이름은 `01_jode_seed42`, `02_sjode_seed42`, `03_gjode_seed42`, `04_spin-ode_stage_1_seed42`다. 이번 정리 시점에는 SSH 연결이 거부되어 원본 `predictions.npz`·`config.json`·`history.csv`를 회수할 수 없었다. 1–200 step 재계산에는 네 폴더의 `predictions.npz`와 `config.json`이 필요하다.
