# 다중 시간척도 Lorenz-96 12D

Lorenz-96 우변에 변수별 속도 계수를 곱했다. 계수의 최대/최소 비율은 30이고, 훈련 궤적의 e-folding 자기상관 시간으로 측정한 비율은 19.55:1이다. 관측 간격은 0.001이며 270개 관측으로 180 step을 예측한다. 다섯 모델은 모두 seed 42, 무잡음 조건에서 약 60분 학습했다. [데이터와 매니페스트](dataset) · [다섯 실행의 데이터 대조](dataset_audit.json)

- [다섯 모델 원본](runs) · [TS-JODE 원본](runs/05_ts-jode_seed42) · [기본 평가 지표](metrics.csv)
- [1–200 step Green CSV](green_all_steps/green_relative_error_all_steps.csv) · [SVG](green_all_steps/green_relative_error_all_steps.svg)
- [주요 7개 시점의 상대오차, 절대오차, 끝 시점 제곱 Frobenius norm](green_metrics.csv)

![다중 시간척도 Lorenz-96의 1–200 step Green 상대오차](green_all_steps/green_relative_error_all_steps.png)

같은 테스트 궤적 8개에서 각각 세 시작점을 뽑아 총 24개 지점을 사용했다. 인접 Jacobian을 선형 보간하고 RK4로 상태전이행렬을 계산했다. 같은 훈련 범위로 좌표를 정규화한 뒤 시작점별 Frobenius 상대오차를 평균했다. 그래프는 퍼센트, 이 폴더의 Green CSV는 비율을 저장한다. 전체 벤치 [통합 CSV](../green_all_horizons.csv)는 퍼센트 단위다.

NumPy와 Matplotlib 환경에서 이 폴더를 기준으로 아래 명령으로 재현한다.

```bash
python analyze_green_all_steps.py runs green_all_steps --ts-jode runs/05_ts-jode_seed42
```

기존 네 모델 원본은 Vast 인스턴스 61677174에서, TS-JODE 원본은 64403152에서 회수했다. TS-JODE 예측과 최적 가중치의 SHA-256은 [원격 체크섬](runs/05_ts-jode_seed42/SHA256SUMS)과 일치한다. TS-JODE의 반사 DFT 시간 스케일은 훈련 궤적 26개에서만 추정했으며, `config.json`의 `scaling`에 12개 시간과 출력 행 배율을 보관했다.
