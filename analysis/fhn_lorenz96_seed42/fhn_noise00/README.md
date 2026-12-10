# FitzHugh–Nagumo with clean observations

[Five-model results and paper figures](results/) · [Dataset and manifest](data/)

| Model | Run archive |
|---|---|
| JacobianODE | [JODE](JODE/) |
| Range-scaled JacobianODE | [sJODE](sJODE/) |
| Green–JacobianODE | [gJODE](gJODE/) |
| Time-scaled JacobianODE | [TS-JODE](TS-JODE/) |
| SPIN-ODE Stage 1 | [SPIN-Stage1](SPIN-Stage1/) |

All five runs use seed 42, a 26/6/8 trajectory split and the same test targets. Each forecast uses 15 observed samples and predicts 10 future samples. The free rollout extends to 100 steps after the initial 15 observations. The SPIN Stage 1 run selected its best validation checkpoint at 58.37 minutes and stopped at 66.02 minutes. Model folders contain the exact saved settings, metrics, predictions and checkpoint weights.
