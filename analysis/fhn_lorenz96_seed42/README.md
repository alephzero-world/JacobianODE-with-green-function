# FHN and Lorenz-96 GPU benchmarks

Four benchmarks, five models per benchmark, and one seed (42). Open a benchmark to find its five run folders, shared dataset, and manuscript results.

| Benchmark | Run folders | Tables and figures |
|---|---|---|
| FHN, clean | [fhn_noise00](fhn_noise00/) | [Results](fhn_noise00/results/) |
| FHN, 5% observation noise | [fhn_noise05](fhn_noise05/) | [Results](fhn_noise05/results/) |
| Standard 12D Lorenz-96 | [lorenz96_standard](lorenz96_standard/) | [Results](lorenz96_standard/results/) |
| 12D Lorenz-96, measured 19.55× timescale separation | [lorenz96_multiscale](lorenz96_multiscale/) | [Results](lorenz96_multiscale/results/) |

Each benchmark contains `JODE/`, `sJODE/`, `gJODE/`, `TS-JODE/`, `SPIN-Stage1/`, `data/`, and `results/`. A model folder contains its run configuration, saved metrics and predictions, plus history and weights where available. Its README identifies the training entry point or the archived source and missing artifacts.

[Window MSE, rollout MSE and Jacobian error for all runs](basic_metrics.csv) · [Green relative error at horizons 1–200](green_all_horizons.csv) · [Green relative error at seven selected horizons](green_key_horizons.csv)

## Verify saved results

Use Python 3.11 or later with NumPy. Install SciPy for matrix-exponential propagation and Matplotlib for the multiscale plot script.

```sh
cd analysis/fhn_lorenz96_seed42
python verify.py
python verify.py --green
```

The first command checks data SHA-256, splits, saved test inputs and analytic Jacobians. It also recomputes state and Jacobian metrics from the recorded predictions. The second command additionally propagates the saved Jacobians and checks each relative-error curve against the published CSV. Pass a benchmark folder name to check one condition. These commands read the archive and do not require GPU training.

All five runs per benchmark share a dataset, training/validation/test split of 26/6/8 trajectories, and saved test references. FHN and standard Lorenz-96 pool physical-coordinate Green errors over 24 origins, using 32 midpoint matrix-exponential substeps per observation interval. The multiscale analysis averages per-origin Frobenius relative errors in training-range-normalized coordinates, using RK4 with linearly interpolated Jacobians. The combined CSV reports percentages.

## Run provenance

FHN and standard Lorenz-96 use 10-step forecast windows and 100-step free rollouts. Multiscale Lorenz-96 uses 180-step forecast windows and 1,800-step free rollouts. The range and time-scaled models used different initialization policies in the FHN and standard Lorenz-96 runs. Both scaled models used inverse output scaling at initialization in the multiscale runs. The comparison reflects each recorded implementation and its settings.

The original data, run settings, and earlier figures remain accessible at the pinned [GPU archive commit](https://github.com/leDecadent/Applied-mathematics/tree/46e336f89d70397d3c9147cdbdb22b16fab77ae1/analysis).
