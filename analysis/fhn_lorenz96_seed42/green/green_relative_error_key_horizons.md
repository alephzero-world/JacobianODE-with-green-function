# Green response 상대오차 핵심 horizon

공통 참 경로의 pooled Frobenius 상대오차(%)다. 8개 테스트 궤적에서 시작점 100·500·900을 사용했다.

| 벤치마크 | 모델 | 1 step | 5 steps | 10 steps | 100 steps | 200 steps |
|---|---|---:|---:|---:|---:|---:|
| FHN · clean | JODE | 12.9% | 4.91% | 86.3% | 72.8% | 65.1% |
| FHN · clean | sJODE | 14% | 5.74% | 71.3% | 99.8% | 87.9% |
| FHN · clean | gJODE | 10.2% | 3.34% | 82.4% | 51.7% | 55.2% |
| FHN · clean | SPIN Stage 1 | 34.4% | 15.3% | 227% | 347% | 1.31e+03% |
| FHN · clean | TS-JODE | 10.6% | 4.33% | 81.8% | 63.7% | 76% |
| FHN · 5% noise | JODE | 42.3% | 38.8% | 138% | 263% | 682% |
| FHN · 5% noise | sJODE | 43.9% | 35.9% | 114% | 762% | 6.51e+03% |
| FHN · 5% noise | gJODE | 43.6% | 57.8% | 214% | 1.18e+04% | 1.43e+06% |
| FHN · 5% noise | SPIN Stage 1 | 45.6% | 26.4% | 138% | 149% | 230% |
| Lorenz96 · 12D clean | JODE | 0.581% | 2.49% | 3.82% | 12% | 19.9% |
| Lorenz96 · 12D clean | sJODE | 1.67% | 7.01% | 10.6% | 43.7% | 36.2% |
| Lorenz96 · 12D clean | gJODE | 0.526% | 2.26% | 3.45% | 10.8% | 17.9% |
| Lorenz96 · 12D clean | SPIN Stage 1 | 3.49% | 14.8% | 21.2% | 61% | 123% |
| Lorenz96 · 12D clean | TS-JODE | 0.311% | 1.45% | 2.19% | 8.28% | 7.17% |
