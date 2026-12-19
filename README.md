# Learning Multiscale Dynamics with JacobianODEs

Output Scaling and Finite-Time Green Responses — MAS560, KAIST

This repository collects the GPU benchmarks and macaque ECoG analyses used in the manuscript. The experiments compare trajectory prediction, instantaneous Jacobian recovery where a reference is available, and finite-time perturbation response.

**Start here:** [Final-revision experiments and diagnostics](reproducibility/final_revision/README.md) · [Reproducibility guide](reproducibility/README.md) · [Synthetic analysis and figure regeneration](reproducibility/synthetic/README.md) · [ECoG data and analysis](ecog/README.md)

The completed synthetic runs can be evaluated on CPU from saved predictions, including the full-matrix Green errors and the additional fast–slow diagnostics. GPU retraining is documented separately. Some historical Lorenz–96 weights and ECoG source artifacts are unavailable in this repository; the reproducibility guide records the available files and access requirements.

| Study | Results and verification |
|---|---|
| FHN, clean | [Dataset and five models](analysis/fhn_lorenz96_seed42/fhn_noise00/) · [Paper tables and figures](analysis/fhn_lorenz96_seed42/fhn_noise00/results/) |
| FHN, clean 20-minute repetitions | [Three models, five seeds each](analysis/fhn_clean_20min_repeats/) · [Paired row intervention results](reproducibility/final_revision/synthetic/results/) |
| FHN, 5% observation noise | [Dataset and five models](analysis/fhn_lorenz96_seed42/fhn_noise05/) · [Paper tables and figures](analysis/fhn_lorenz96_seed42/fhn_noise05/results/) |
| Standard 12D Lorenz-96 | [Dataset and five models](analysis/fhn_lorenz96_seed42/lorenz96_standard/) · [Additional 5% JODE fit](analysis/fhn_lorenz96_seed42/lorenz96_standard/JODE-5pct/) · [Paper tables and figures](analysis/fhn_lorenz96_seed42/lorenz96_standard/results/) |
| 12D Lorenz-96 with measured 19.55× timescale separation | [Dataset and five models](analysis/fhn_lorenz96_seed42/lorenz96_multiscale/) · [Paper tables and figures](analysis/fhn_lorenz96_seed42/lorenz96_multiscale/results/) |
| Macaque ECoG | [NREM-like/REM-like results, IOI studies, code and inputs](ecog/README.md) |

The [GPU benchmark index](analysis/fhn_lorenz96_seed42/) covers 20 seed-42 runs. It describes the data checks, metric recomputation, and training provenance. [Window MSE, rollout MSE and Jacobian error CSV](analysis/fhn_lorenz96_seed42/basic_metrics.csv) · [Green relative error, steps 1–200](analysis/fhn_lorenz96_seed42/green_all_horizons.csv)
