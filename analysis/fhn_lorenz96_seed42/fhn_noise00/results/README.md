# FitzHugh–Nagumo with clean observations

Two state variables with no observation noise. The SPIN Stage 1 checkpoint was selected at 58.37 minutes in a run that ended at 66.02 minutes.
All five models use seed 42 and the same split of 26 training, 6 validation, and 8 test trajectories. [Benchmark data](../data/)

The table reports physical-coordinate test MSE over 10-step forecast windows and 100-step rollouts. Bold marks the smallest value in each column.

| Model | Window MSE | Rollout MSE | Jacobian relative error | Green relative error (10 steps) |
| --- | ---: | ---: | ---: | ---: |
| [JODE](../JODE/) | 0.00191148 | 0.169093 | 49.76% | 86.34% |
| [sJODE](../sJODE/) | 0.00188158 | 0.0456597 | 51.15% | **71.29%** |
| [gJODE](../gJODE/) | **0.000749576** | 0.0596892 | 46.94% | 82.38% |
| [SPIN Stage 1](../SPIN-Stage1/) | 0.00172228 | **0.00228606** | 61.81% | 227.08% |
| [TS-JODE](../TS-JODE/) | 0.00161142 | 0.203991 | **44.70%** | 81.75% |

[Full-precision test metrics](basic_metrics.csv) · [Green error at steps 1–200](green_all_horizons.csv) · [Green error at seven selected horizons](green_key_horizons.csv)

## Green response

Green error pools physical-coordinate Frobenius errors over 24 origins. The calculation uses the saved Jacobians along the reference test trajectories.

![Five-model Green relative error over 1–200 steps for FitzHugh–Nagumo with clean observations](green_relative_error.png)

[Download the vector figure](green_relative_error.svg)

## Supplementary FHN diagnostics

The validation figure tracks clean-state MSE on a logarithmic axis for JODE, sJODE, gJODE, and SPIN Stage 1. Markers identify the selected checkpoints.

![Four-model validation clean-state MSE over training time](validation_mse_convergence.png)

The directional Green analysis uses the archived 60-minute JODE, sJODE, and gJODE checkpoints. Two cohorts of 192 phase-balanced starts represent the original and unused trajectories. The direction calculation uses the 67 and 69 starts, respectively, with two separable negative real eigenvalues of the training-range-normalized reference Jacobian. The CSV reports absolute response-vector errors in these normalized coordinates at 1, 5, and 10 steps, with equal weighting across trajectories. [Directional errors](green_fast_slow.csv) · [Evaluation protocol](https://github.com/leDecadent/Applied-mathematics/blob/4da0579ea38dda62ae434d4ac81592143f0a3150/gpu_fhn_reanalysis/README.ko.md) · [Run report](https://github.com/leDecadent/Applied-mathematics/blob/ba935455805f5ea64dc757602f3bdee1905d08a4/analysis/overnight_60min_seed42_20261205/REPORT.ko.md)
