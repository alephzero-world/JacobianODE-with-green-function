# JacobianODE and finite-time response

This branch collects the GPU benchmarks and macaque ECoG analyses for the first manuscript draft. The experiments compare trajectory prediction, instantaneous Jacobian recovery where a reference is available, and finite-time perturbation response.

| Study | Results and verification |
|---|---|
| FHN, clean and 5% observation noise | [Four-model report, source and rerun instructions](analysis/fhn_seed42_four_models/README.md) · [Clean TS-JODE](analysis/fhn_lorenz96_seed42/fhn00_ts_jode) · [Noisy TS-JODE](analysis/fhn_lorenz96_seed42/fhn05_ts_jode) |
| Standard 12D Lorenz-96 | [Data and five model runs](analysis/fhn_lorenz96_seed42/lorenz96_standard/README.md) |
| 12D Lorenz-96 with measured 19.55× timescale separation | [Data, five model runs and Green calculation](analysis/fhn_lorenz96_seed42/lorenz96_multiscale/README.md) |
| Macaque ECoG | [NREM-like/REM-like results, IOI studies, code and inputs](ecog/README.md) |

The [combined benchmark report](analysis/fhn_lorenz96_seed42/README.md) covers 20 seed-42 runs. Within each benchmark the five models share the recorded dataset, split and saved test targets. The report specifies the differences in training and evaluation. [Window MSE, rollout MSE and Jacobian error CSV](analysis/fhn_lorenz96_seed42/basic_metrics.csv) · [Green relative error, steps 1–200](analysis/fhn_lorenz96_seed42/green_all_horizons.csv)

FHN and standard Lorenz-96 pool physical-coordinate Green errors across 24 origins. Multiscale Lorenz-96 averages origin-wise relative errors after training-range coordinate normalization. The multiscale CSV uses fractions for relative errors and also includes absolute errors. The combined CSV uses percentages. [FHN and standard Lorenz-96 Green recomputation](analysis/fhn_lorenz96_seed42/verified_green/README.md)

The synthetic archive is preserved from commit [`46e336f`](https://github.com/leDecadent/Applied-mathematics/commit/46e336f89d70397d3c9147cdbdb22b16fab77ae1). The historical CPU experiments are archived on their original branches. The FHN source snapshot includes the shared windowing function under `exp01_vanderpol` because the FHN loader imports it.
