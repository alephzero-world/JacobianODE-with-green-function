> 2026-12-07 재검증: [1–200 step 재계산 그래프와 데이터 대조](verified_green/README.md)를 우선 확인하세요. FHN 5% TS-JODE를 추가했고, 과거 7개 지점 그래프는 서로 다른 좌표·출발점·집계 방식으로 계산되어 새 그래프와 수치를 직접 비교할 수 없습니다. 기본 Lorenz-96과 20× 다중 시간척도 Lorenz-96은 서로 다른 데이터입니다. 20× TS-JODE 완료 결과는 확인되지 않았습니다.

# FHN과 Lorenz-96의 seed 42 비교

JODE, sJODE, gJODE, SPIN-ODE Stage 1의 네 모델의 16개 실행과 FHN 0%·기본 Lorenz-96 TS-JODE 실행을 모았다.

- [FHN 설정, 결과, 원본 파일과 재현 코드](../fhn_seed42_four_models/README.md)
- [기본 Lorenz-96 설정, 결과와 TS-JODE 그래프](lorenz96_standard/README.md)
- [다중 시간척도 Lorenz-96 설정과 보관된 결과](lorenz96_multiscale/README.md)
- [18개 실행 기본 지표 CSV](basic_metrics.csv) · [1·5·10·20·50·100·200 step Green 상대오차 CSV](green_key_horizons.csv)

## 결과 요약

굵은 값은 같은 조건에서 가장 작은 오차다. 상태 MSE는 물리 좌표에서 계산했다. FHN과 기본 Lorenz-96의 상태 예측은 10-step window와 100-step rollout이며, 다중 시간척도 Lorenz-96은 180-step window와 1,800-step rollout이다.

| 조건 | 모델 | Window MSE | Rollout MSE | Jacobian 상대오차 | Green 10-step 상대오차 |
|---|---|---:|---:|---:|---:|
| FHN 0% | JODE | 0.00191148 | 0.169093 | 49.76% | 86.34% |
| FHN 0% | sJODE | 0.00188158 | 0.0456597 | 51.15% | **71.29%** |
| FHN 0% | gJODE | **0.000749576** | 0.0596892 | 46.94% | 82.38% |
| FHN 0% | SPIN | 0.00172228 | **0.00228606** | 61.81% | 227.08% |
| FHN 0% | TS-JODE | 0.00161142 | 0.203991 | **44.70%** | 81.75% |
| FHN 5% | JODE | 0.0506677 | 2.16177 | 75.41% | 137.67% |
| FHN 5% | sJODE | 0.0531477 | 2.0188 | 76.07% | **113.80%** |
| FHN 5% | gJODE | 0.0476192 | 2.11561 | **75.31%** | 213.92% |
| FHN 5% | SPIN | **0.0361381** | **0.15002** | 81.48% | 138.08% |
| Lorenz-96 기본 | JODE | 0.00173359 | 0.83274 | 2.90% | 3.82% |
| Lorenz-96 기본 | sJODE | 0.0144416 | 2.52693 | 9.25% | 10.64% |
| Lorenz-96 기본 | gJODE | 0.00146352 | 0.529593 | 2.61% | 3.45% |
| Lorenz-96 기본 | SPIN | 0.0174033 | 2.83523 | 16.51% | 21.19% |
| Lorenz-96 기본 | TS-JODE | **0.00078523** | **0.081347** | **1.54%** | **2.19%** |
| Lorenz-96 다중 시간척도 | JODE | 11.2515 | 20.9609 | 94.88% | 50.86% |
| Lorenz-96 다중 시간척도 | sJODE | 11.1666 | 25.3374 | **55.95%** | **27.64%** |
| Lorenz-96 다중 시간척도 | gJODE | 10.233 | 15.9249 | 97.13% | 51.68% |
| Lorenz-96 다중 시간척도 | SPIN | **7.0448** | **15.0789** | 97.79% | 49.33% |

FHN 0%와 기본 Lorenz-96 TS-JODE는 match-physical 초기화를 적용했다. 기존 sJODE 결과는 초기화 보정 없이 학습했으므로 두 실행의 차이는 시간 스케일과 초기화 보정이 함께 반영된다. FHN 0% TS-JODE는 동일 훈련 궤적에서 반사 DFT로 계산한 시간 대각값 (0.27148, 0.97753)을 사용했다. [TS-JODE 실행 및 분석 자료](fhn00_ts_jode/README.md)

FHN과 기본 Lorenz-96의 Green 상대오차는 물리 좌표에서 24개 시작점의 Frobenius norm을 합쳐 계산했다. 다중 시간척도 Lorenz-96은 공통 훈련 범위로 정규화한 행렬에서 시작점별 상대오차를 구해 평균했다. 관측 간격과 Green 오차의 집계 방식이 다르므로 같은 조건 안에서 모델을 비교한다. 기본 Lorenz-96은 채널별 시간 배율을 추가하지 않은 표준식이다.

기존 15개 실행과 두 TS-JODE 실행은 약 60분에 시간 제한으로 종료했다. FHN 0% SPIN은 기존 고정 학습률 run의 seed 42 결과를 재사용했다. 58.37분의 검증 최적 체크포인트를 평가했고, 학습은 66.02분에 plateau로 종료됐다.

## Green 상대오차 곡선

FHN 0%·5%와 기본 Lorenz-96은 1–200 step 전체를 계산했다. 다중 시간척도 Lorenz-96은 위 CSV에 7개 시점을 보관했다.

![FHN과 기본 Lorenz-96의 1–200 step Green 상대오차](green/green_relative_error_1_200.png)

[그래프 SVG](green/green_relative_error_1_200.svg) · [1–200 step 원본 수치 CSV](green/green_relative_error_all_horizons.csv) · [분석 코드](green/plot_green_relative_error.py)

## 발표용 개별 Green 그래프

- [FHN 0% — TS-JODE 포함](fhn00_ts_jode/green_fhn00.png) · [SVG](fhn00_ts_jode/green_fhn00.svg)
- [기본 Lorenz-96 — TS-JODE 포함](lorenz96_standard/green_ts_jode/green_relative_error_ts_jode.png) · [SVG](lorenz96_standard/green_ts_jode/green_relative_error_ts_jode.svg) · [7시점 CSV](lorenz96_standard/green_ts_jode/green_relative_error_ts_jode.csv)
- [다중 시간척도 Lorenz-96](lorenz96_multiscale/green_multitime.png) · [SVG](lorenz96_multiscale/green_multitime.svg)

FHN은 1–200 step의 물리 좌표 pooled 상대오차다. 기본 Lorenz 그래프와 다중 시간척도 Lorenz 그래프는 7개 시점의 정규화 좌표 시작점별 상대오차 평균이다. 기본 Lorenz와 다중 시간척도 Lorenz는 서로 다른 데이터셋이다. 다중 시간척도 TS-JODE 결과는 아직 확보되지 않았다.
