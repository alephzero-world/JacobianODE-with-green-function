# Multiscale Lorenz-96 (12D)

The coordinate-dependent rate factors span 30×. The measured training-trajectory autocorrelation e-folding times span 19.55×.
All five models use seed 42 and the same split of 26 training, 6 validation, and 8 test trajectories. [Benchmark data](../data/)

The table reports physical-coordinate test MSE over 180-step forecast windows and 1800-step rollouts. Bold marks the smallest value in each column.

| Model | Window MSE | Rollout MSE | Jacobian relative error | Green relative error (10 steps) |
| --- | ---: | ---: | ---: | ---: |
| [JODE](../JODE/) | 11.2515 | 20.9609 | 94.88% | 50.86% |
| [sJODE](../sJODE/) | 11.1666 | 25.3374 | 55.95% | **27.64%** |
| [gJODE](../gJODE/) | 10.233 | 15.9249 | 97.13% | 51.68% |
| [SPIN Stage 1](../SPIN-Stage1/) | **7.0448** | **15.0789** | 97.79% | 49.33% |
| [TS-JODE](../TS-JODE/) | 10.6083 | 23.8839 | **52.87%** | 28.79% |

[Full-precision test metrics](basic_metrics.csv) · [Green error at steps 1–200](green_all_horizons.csv) · [Green error at seven selected horizons](green_key_horizons.csv)

## Green response

Green error is the mean of 24 origin-wise Frobenius relative errors, computed after training-range coordinate normalization.

The native evaluation files also contain absolute entry errors and endpoint norms. They store relative errors as fractions. [All horizons](green_absolute_and_relative.csv) · [Selected-horizon diagnostics](green_endpoint_diagnostics.csv)

![Five-model Green relative error over 1–200 steps for Multiscale Lorenz-96 (12D)](green_relative_error.png)

[Download the vector figure](green_relative_error.svg)
