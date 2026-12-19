# JODE with 5% observation noise on standard Lorenz–96

One seed-42 JODE was trained on an NVIDIA A100 PCIe 40 GB for 3,600 seconds. The selected checkpoint is update 3,780 of 51,362 updates. The model has two 512-unit hidden layers and 343,184 parameters. The 26/6/8 clean trajectories, seed, learning settings, model size, and nominal time budget follow the [archived clean run](../JODE/). The 5% run uses noisy histories and clean targets for validation. The exact full dependency revision of the clean historical run was not captured, and time budgets do not guarantee equal update counts.

Noise is independent Gaussian per time and coordinate, with standard deviation 0.05 times the RMS across training states and coordinates, 0.21751887064822983. Training, validation and test observations are noised using seed 20261115. The clean dataset and its split remain available in [data](../data/). Evaluation reports both noisy and clean test histories against clean targets. Jacobian estimates and Green responses are evaluated on clean reference states.

| Quantity | Clean training | 5% training |
| --- | ---: | ---: |
| Forecast MSE, clean history | 0.00173359 | 0.01913312 |
| Forecast MSE, noisy history | — | 0.12959163 |
| Jacobian relative error | 2.90% | 9.75% |
| Jacobian entry MSE | 0.00468856 | 0.05318883 |
| Mean Jacobian Frobenius error | 0.780838 | 2.713821 |
| Green error, 100 steps | 11.98% | 44.73% |
| Green error, 200 steps | 19.90% | 44.35% |

The published 5% Jacobian entry MSE is 0.053 ± 0.006 and mean Frobenius error is 2.7 ± 0.2 across five initializations. Model size, dataset and selection differ. Forecast MSE comparisons with the paper are not fully matched because the exact test-input and target conventions have not been established. No causality or multi-seed robustness conclusion follows from one run.

## Results and source

[Configuration](results/config.json) · [Metrics](results/metrics.json) · [Predictions](results/predictions.npz) · [Selected checkpoint](results/best_params.npz) · [All saved checkpoints](results/checkpoints/) · [SHA-256 checksums](checksums.sha256) · [History](results/history.csv) · [Training log](train.log) · [Actual package versions](environment-freeze.txt) · [Graph](results/green_comparison/green_noise_comparison.png) · [200-horizon CSV](results/green_comparison/green_noise_comparison.csv)

The captured GPU training implementation is [RUN_FHN_GPU_PILOT.py](RUN_FHN_GPU_PILOT.py) with the [support code snapshot](code/). [run_noise05.py](run_noise05.py) supplies the run settings. Its dataset path was adjusted after the run to point to the shared repository dataset; training logic was unchanged. The clean baseline selected checkpoint is unavailable, but its predictions are archived. This run's full training environment uses Python 3.12.3; the full installed package list includes plotting packages installed after training.

## Evaluation replay

From this directory, with NumPy, SciPy and Matplotlib installed:

```sh
python compare.py results/predictions.npz
python green_compare.py --archive ../JODE/predictions.npz --noisy results/predictions.npz --reference ../results/green_all_horizons.csv --output replay
```

The Green replay uses 24 fixed origins, physical coordinates, linear interpolation of saved Jacobians and 32 exponential midpoint substeps. It checks that the clean curve reproduces all 200 archived values before saving the comparison. It is a shared-path perturbation-response evaluation, not a derivative of the full forecast algorithm.

## GPU training

On a Linux NVIDIA GPU host with Python 3.11 or 3.12, create a virtual environment and install `jax[cuda13]==0.8.1`, `flax==0.12.1`, `optax==0.2.6`, `orbax-checkpoint==0.11.30`, NumPy and SciPy. Check driver and wheel compatibility. The recorded environment is in `environment-freeze.txt`.

```sh
python run_noise05.py --output check --check
python run_noise05.py --output new-run
```

Choose a new output directory. A check performs no training; reproducing the fit requires a compatible GPU. `compare.py` and `green_compare.py` run on CPU.
