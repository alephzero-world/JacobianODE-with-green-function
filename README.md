# JacobianODE and finite-time response

This branch collects the GPU benchmarks and macaque ECoG analyses for the first manuscript draft. The experiments compare trajectory prediction, instantaneous Jacobian recovery where a reference is available, and finite-time perturbation response.

| Study | Results and verification |
|---|---|
| FHN, clean | [Dataset and five models](analysis/fhn_lorenz96_seed42/fhn_noise00/) · [Paper tables and figures](analysis/fhn_lorenz96_seed42/fhn_noise00/results/) |
| FHN, 5% observation noise | [Dataset and five models](analysis/fhn_lorenz96_seed42/fhn_noise05/) · [Paper tables and figures](analysis/fhn_lorenz96_seed42/fhn_noise05/results/) |
| Standard 12D Lorenz-96 | [Dataset and five models](analysis/fhn_lorenz96_seed42/lorenz96_standard/) · [Paper tables and figures](analysis/fhn_lorenz96_seed42/lorenz96_standard/results/) |
| 12D Lorenz-96 with measured 19.55× timescale separation | [Dataset and five models](analysis/fhn_lorenz96_seed42/lorenz96_multiscale/) · [Paper tables and figures](analysis/fhn_lorenz96_seed42/lorenz96_multiscale/results/) |
| Macaque ECoG | [NREM-like/REM-like results, IOI studies, code and inputs](ecog/README.md) |

The [GPU benchmark index](analysis/fhn_lorenz96_seed42/) covers 20 seed-42 runs. It describes the data checks, metric recomputation, and training provenance. [Window MSE, rollout MSE and Jacobian error CSV](analysis/fhn_lorenz96_seed42/basic_metrics.csv) · [Green relative error, steps 1–200](analysis/fhn_lorenz96_seed42/green_all_horizons.csv)
