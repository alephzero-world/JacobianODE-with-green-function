# FHN GPU training

This directory contains the GPU runners shared by the [clean FHN benchmark](../../fhn_noise00/) and the [5% observation-noise benchmark](../../fhn_noise05/). Each model directory holds the original configuration, training history, selected checkpoint, and saved test outputs.

From `analysis/fhn_lorenz96_seed42`, print a model’s archived configuration:

```sh
python -m shared.fhn.run --noise 0 --model TS-JODE --plan
```

Train on Linux with Python 3.11 or 3.12 and an NVIDIA GPU. The setup command takes the CUDA major version. The recipe below uses CUDA 13.

```sh
bash shared/fhn/setup_gpu.sh 13
shared/fhn/.venv/bin/python -m shared.fhn.run --noise 0 --model TS-JODE --check
shared/fhn/.venv/bin/python -m shared.fhn.run --noise 0 --model TS-JODE --output reproduced/fhn_noise00/TS-JODE
```

Choose noise `0` or `5` and model `JODE`, `sJODE`, `gJODE`, `TS-JODE`, or `SPIN-Stage1`. The check runs a forward and gradient pass without training. Training writes to a new directory. Hardware and load can change the number of updates reached within the archived time limit.

The JODE-family runner uses the archived FHN quadrature, trajectory loss, teacher forcing and RK4 settings. TS-JODE derives its fixed row scaling from complete training trajectories with the reflected-DFT RMS estimator, then inversely scales the last affine layer at initialization. The legacy sJODE model uses output-range scaling with the historical initialization. [Four-model training source](https://github.com/leDecadent/Applied-mathematics/blob/46e336f89d70397d3c9147cdbdb22b16fab77ae1/analysis/fhn_seed42_four_models/RUN_FHN_GPU_PILOT.py) · [Archived TS-JODE launcher](https://github.com/leDecadent/Applied-mathematics/blob/46e336f89d70397d3c9147cdbdb22b16fab77ae1/analysis/fhn_lorenz96_seed42/fhn00_ts_jode/RUN_MATCHED_SJODE.py)

SPIN-ODE Stage 1 imports the pinned upstream implementation. Its module imports a PyTorch collation utility, which is why the environment setup includes the CPU PyTorch wheel. All five training arms run on the JAX GPU backend. [SPIN-ODE v1.0.0 source](https://github.com/pvvq/SPIN-ODE/tree/3010e2b991df5ab92091855a2164af0f49b577fb)
