# Standard Lorenz-96 (12D)

The 12-variable benchmark uses a common rate for all coordinates.
All five models use seed 42 and the same split of 26 training, 6 validation, and 8 test trajectories. [Benchmark data](../data/)

The table reports physical-coordinate test MSE over 10-step forecast windows and 100-step rollouts. Bold marks the smallest value in each column.

| Model | Window MSE | Rollout MSE | Jacobian relative error | Green relative error (10 steps) |
| --- | ---: | ---: | ---: | ---: |
| [JODE](../JODE/) | 0.00173359 | 0.83274 | 2.90% | 3.82% |
| [sJODE](../sJODE/) | 0.0144416 | 2.52693 | 9.25% | 10.64% |
| [gJODE](../gJODE/) | 0.00146352 | 0.529593 | 2.61% | 3.45% |
| [SPIN Stage 1](../SPIN-Stage1/) | 0.0174033 | 2.83523 | 16.51% | 21.19% |
| [TS-JODE](../TS-JODE/) | **0.000785234** | **0.0813472** | **1.54%** | **2.19%** |

[Full-precision test metrics](basic_metrics.csv) · [Green error at steps 1–200](green_all_horizons.csv) · [Green error at seven selected horizons](green_key_horizons.csv)

## Green response

Green error pools physical-coordinate Frobenius errors over 24 origins. The calculation uses the saved Jacobians along the reference test trajectories.

![Five-model Green relative error over 1–200 steps for Standard Lorenz-96 (12D)](green_relative_error.png)

[Download the vector figure](green_relative_error.svg)
