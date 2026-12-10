# FitzHugh–Nagumo with 5% observation noise

Gaussian noise was added to both observed state variables. Evaluation uses the clean reference trajectories.
All five models use seed 42 and the same split of 26 training, 6 validation, and 8 test trajectories. [Benchmark data](../data/)

The table reports physical-coordinate test MSE over 10-step forecast windows and 100-step rollouts. Bold marks the smallest value in each column.

| Model | Window MSE | Rollout MSE | Jacobian relative error | Green relative error (10 steps) |
| --- | ---: | ---: | ---: | ---: |
| [JODE](../JODE/) | 0.0506677 | 2.16177 | 75.41% | 137.67% |
| [sJODE](../sJODE/) | 0.0531477 | 2.0188 | 76.07% | 113.80% |
| [gJODE](../gJODE/) | 0.0476192 | 2.11561 | 75.31% | 213.92% |
| [SPIN Stage 1](../SPIN-Stage1/) | **0.0361381** | **0.15002** | 81.48% | 138.08% |
| [TS-JODE](../TS-JODE/) | 0.0557971 | 2.00289 | **68.52%** | **110.76%** |

[Full-precision test metrics](basic_metrics.csv) · [Green error at steps 1–200](green_all_horizons.csv) · [Green error at seven selected horizons](green_key_horizons.csv)

## Green response

Green error pools physical-coordinate Frobenius errors over 24 origins. The calculation uses the saved Jacobians along the reference test trajectories.

![Five-model Green relative error over 1–200 steps for FitzHugh–Nagumo with 5% observation noise](green_relative_error.png)

[Download the vector figure](green_relative_error.svg)

## Supplementary FHN diagnostics

The validation figure tracks clean-state MSE for the three archived 60-minute JODE, sJODE, and gJODE fits under 5% observation noise. Markers identify the selected checkpoints.

![Three-model validation clean-state MSE over training time](validation_mse_convergence.png)

The directional Green analysis uses the archived 60-minute JODE, sJODE, and gJODE checkpoints. Two cohorts of 192 phase-balanced starts represent the original and unused trajectories. The direction calculation uses the 67 and 69 starts, respectively, with two separable negative real eigenvalues of the training-range-normalized reference Jacobian. The CSV reports absolute response-vector errors in these normalized coordinates at 1, 5, and 10 steps, with equal weighting across trajectories. [Directional errors](green_fast_slow.csv) · [Evaluation protocol](https://github.com/leDecadent/Applied-mathematics/blob/4da0579ea38dda62ae434d4ac81592143f0a3150/gpu_fhn_reanalysis/README.ko.md) · [Run report](https://github.com/leDecadent/Applied-mathematics/blob/ba935455805f5ea64dc757602f3bdee1905d08a4/analysis/overnight_60min_seed42_20261205/REPORT.ko.md)
