# FitzHugh–Nagumo with 5% observation noise

[Five-model results and paper figures](results/) · [Dataset and manifest](data/)

| Model | Run archive |
|---|---|
| JacobianODE | [JODE](JODE/) |
| Range-scaled JacobianODE | [sJODE](sJODE/) |
| Green–JacobianODE | [gJODE](gJODE/) |
| Time-scaled JacobianODE | [TS-JODE](TS-JODE/) |
| SPIN-ODE Stage 1 | [SPIN-Stage1](SPIN-Stage1/) |

All five runs use seed 42 and the same 26/6/8 trajectory split. Both state channels receive independent Gaussian observation noise in all splits, with per-channel standard deviation 0.0594986 computed from training signal power. Forecast errors use clean targets. Each forecast uses 15 observed samples and predicts 10 future samples. The free rollout extends to 100 steps after the initial 15 observations. Model folders contain the exact saved settings, metrics, predictions and checkpoint weights.
