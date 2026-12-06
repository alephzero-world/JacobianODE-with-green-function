# FHN과 Lorenz-96의 seed 42 최종 비교

FHN 0%, FHN 5%, 기본 Lorenz-96, 다중 시간척도 Lorenz-96에서 JODE, sJODE, gJODE, SPIN Stage 1, TS-JODE를 비교한 20개 실행이다. 각 벤치에서 다섯 모델의 데이터 SHA-256, 26/6/8 훈련·검증·테스트 분할, 저장된 테스트 기준값을 대조했다. 이번 비교에서 `not common bench`로 분류된 실행은 없다.

[20개 실행 기본 지표 CSV](basic_metrics.csv) · [1–200 step Green CSV](green_all_horizons.csv) · [주요 7개 시점 Green CSV](green_key_horizons.csv)

| 벤치 | Green PNG | SVG | 원본 결과 및 설정 |
|---|---|---|---|
| FHN 0% | [PNG](verified_green/green_fhn00.png) | [SVG](verified_green/green_fhn00.svg) | [기준 모델](../fhn_seed42_four_models/runs/noise00) · [TS-JODE](fhn00_ts_jode/runs/TS-JODE) |
| FHN 5% | [PNG](verified_green/green_fhn05.png) | [SVG](verified_green/green_fhn05.svg) | [기준 모델](../fhn_seed42_four_models/runs/noise05) · [TS-JODE](fhn05_ts_jode/runs/TS-JODE) |
| 기본 Lorenz-96 | [PNG](verified_green/green_lorenz96.png) | [SVG](verified_green/green_lorenz96.svg) | [다섯 모델](lorenz96_standard/runs) |
| 다중 시간척도 Lorenz-96 | [PNG](lorenz96_multiscale/green_all_steps/green_relative_error_all_steps.png) | [SVG](lorenz96_multiscale/green_all_steps/green_relative_error_all_steps.svg) | [다섯 모델](lorenz96_multiscale/runs) |

## 결과 요약

굵은 값은 같은 벤치에서 가장 작은 오차다. 상태 MSE는 물리 좌표에서 계산했다. FHN과 기본 Lorenz-96은 10-step window와 100-step rollout, 다중 시간척도 Lorenz-96은 180-step window와 1,800-step rollout이다.

| 벤치 | 모델 | Window MSE | Rollout MSE | Jacobian Rel. Error | Green Rel. Error (10 step) |
|---|---|---:|---:|---:|---:|
| FHN 0% | JODE | 0.00191148 | 0.169093 | 49.76% | 86.34% |
| FHN 0% | sJODE | 0.00188158 | 0.0456597 | 51.15% | **71.29%** |
| FHN 0% | gJODE | **0.000749576** | 0.0596892 | 46.94% | 82.38% |
| FHN 0% | SPIN | 0.00172228 | **0.00228606** | 61.81% | 227.08% |
| FHN 0% | TS-JODE | 0.00161142 | 0.203991 | **44.70%** | 81.75% |
| FHN 5% | JODE | 0.0506677 | 2.16177 | 75.41% | 137.67% |
| FHN 5% | sJODE | 0.0531477 | 2.0188 | 76.07% | 113.80% |
| FHN 5% | gJODE | 0.0476192 | 2.11561 | 75.31% | 213.92% |
| FHN 5% | SPIN | **0.0361381** | **0.15002** | 81.48% | 138.08% |
| FHN 5% | TS-JODE | 0.0557971 | 2.00289 | **68.52%** | **110.76%** |
| Lorenz-96 기본 | JODE | 0.00173359 | 0.83274 | 2.90% | 3.82% |
| Lorenz-96 기본 | sJODE | 0.0144416 | 2.52693 | 9.25% | 10.64% |
| Lorenz-96 기본 | gJODE | 0.00146352 | 0.529593 | 2.61% | 3.45% |
| Lorenz-96 기본 | SPIN | 0.0174033 | 2.83523 | 16.51% | 21.19% |
| Lorenz-96 기본 | TS-JODE | **0.000785234** | **0.0813472** | **1.54%** | **2.19%** |
| Lorenz-96 다중 시간척도 | JODE | 11.2515 | 20.9609 | 94.88% | 50.86% |
| Lorenz-96 다중 시간척도 | sJODE | 11.1666 | 25.3374 | 55.95% | **27.64%** |
| Lorenz-96 다중 시간척도 | gJODE | 10.233 | 15.9249 | 97.13% | 51.68% |
| Lorenz-96 다중 시간척도 | SPIN | **7.0448** | **15.0789** | 97.79% | 49.33% |
| Lorenz-96 다중 시간척도 | TS-JODE | 10.6083 | 23.8839 | **52.87%** | 28.79% |

FHN과 기본 Lorenz-96의 Green 오차는 물리 좌표에서 24개 시작점의 Frobenius norm을 합쳐 계산했다. 다중 시간척도 Lorenz-96은 훈련 범위로 정규화한 상태전이행렬에서 시작점별 상대오차를 평균했다. 각 벤치 안에서는 같은 시작점과 계산법으로 비교했다. [FHN·기본 Lorenz 계산 및 데이터 대조](verified_green/README.md) · [다중 시간척도 계산 및 데이터 대조](lorenz96_multiscale/README.md)

FHN과 기본 Lorenz-96의 TS-JODE와 아카이브된 sJODE에는 초기화 보정 조건 차이가 있다. 다중 시간척도 비교에서는 sJODE와 TS-JODE 모두 마지막 층에 역스케일 초기화를 적용했다. FHN 0% SPIN은 기존 고정 학습률 실행을 사용했으며, 58.37분 시점의 최적 체크포인트를 평가했다. 해당 실행은 66.02분에 종료됐다.
