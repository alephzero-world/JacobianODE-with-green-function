# Multiscale Lorenz-96 (12D)

The model multiplies each coordinate’s Lorenz-96 right-hand side by a fixed rate factor. Those factors span 30×. The e-folding times measured from training-set channel autocorrelation span 19.55×. The data use a 0.001 observation interval, with 270 observed samples and a 180-step target in each prediction window. All five models use the same clean split of 26 training, six validation and eight test trajectories, seed 42 and an approximately 60-minute training budget. [Data manifest](data/manifest.json) · [Benchmark data](data/lorenz96_multiscale_20x.npz)

## Saved runs

| Model | Configuration | Training record |
| --- | --- | --- |
| [JODE](JODE/) | [Config](JODE/config.json) | [History](JODE/history.csv) |
| [sJODE](sJODE/) | [Config](sJODE/config.json) | [History](sJODE/history.csv) |
| [gJODE](gJODE/) | [Config](gJODE/config.json) | [History](gJODE/history.csv) |
| [TS-JODE](TS-JODE/) | [Config](TS-JODE/config.json) | [History](TS-JODE/history.csv) |
| [SPIN Stage 1](SPIN-Stage1/) | [Config](SPIN-Stage1/config.json) | [History](SPIN-Stage1/history.csv) |

Every model folder includes the saved predictions, metrics, run configuration and training history. Selected weights are available for [TS-JODE](TS-JODE/best_params.npz). The other four run archives lack their weights. [TS-JODE original checksums](TS-JODE/SHA256SUMS)

The archived configs establish the RK4 (3/8 rule) and clipped AdamW settings for the JODE family and the Kvaerno3 and fixed-rate Adam settings for SPIN Stage 1. The historical run record states that sJODE and TS-JODE both used inverse final-layer initialization. The recorded anchor-quadrature labels differ across versions. An archived related runner computes the number of nodes from the observation-window length but logs a fixed count of 58. Exact deployed Python source has not been verified for these five multiscale runs, so use the saved predictions to replay the paper figures. [Original multiscale result archive](https://github.com/leDecadent/Applied-mathematics/tree/46e336f/analysis/fhn_lorenz96_seed42/lorenz96_multiscale)

## Replaying the paper results

From this directory, use NumPy, SciPy and Matplotlib to verify the saved metrics and all 200 Green horizons. The Green analysis integrates the reference-path Jacobians with RK4, transforms both responses to training-range coordinates and averages the Frobenius relative errors across 24 shared origins. [Paper results and figures](results/README.md)

```sh
python ../verify.py lorenz96_multiscale --green
python analyze_green_all_steps.py . replay
```

The standalone analysis writes a CSV with relative errors as fractions and a PNG and SVG with relative errors in percent.
