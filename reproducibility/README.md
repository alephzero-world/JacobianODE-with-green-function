# Reproducibility guide

This page records the implementation links, run settings, checkpoints, package versions, archive identities and evaluation commands behind the original benchmark fits. For the final revision, see the [new diagnostics and reproduction instructions](final_revision/README.md), including the 15 clean FHN repeat checkpoints and held-out sleep Jacobian-action comparison. The two study designs use different checkpoint-selection rules and are documented separately.

## 1. Locate the results

| Experiment | Configuration, data, prediction and weights | Analysis |
| --- | --- | --- |
| Clean FHN | [Run folders](../analysis/fhn_lorenz96_seed42/fhn_noise00/) | [Results](../analysis/fhn_lorenz96_seed42/fhn_noise00/results/) |
| Noisy FHN (5%) | [Run folders](../analysis/fhn_lorenz96_seed42/fhn_noise05/) | [Results](../analysis/fhn_lorenz96_seed42/fhn_noise05/results/) |
| Standard 12D Lorenz–96 (L96-U) | [Run folders](../analysis/fhn_lorenz96_seed42/lorenz96_standard/) | [Results](../analysis/fhn_lorenz96_seed42/lorenz96_standard/results/) |
| Multiscale 12D Lorenz–96 (L96-M) | [Run folders](../analysis/fhn_lorenz96_seed42/lorenz96_multiscale/) | [Results](../analysis/fhn_lorenz96_seed42/lorenz96_multiscale/results/) |
| Activity-selected ECoG (IOI) | [Processed-input manifest](../ecog/data/IOI_2s_Panel_seed20261129/) | [Four-model report](../ecog/analysis/final_hypothesis2_ioi_four_methods/), [TS-JODE run](../ecog/analysis/ioi-tsjode-4c2c790/) |
| Sleep-state ECoG | [Processed-input manifest](../ecog/data/H1_4s_Epochs_20261128_153821/) | [Four-model report and figures](../ecog/analysis/final_hypothesis1_h1_four_methods/) |

## 2. Synthetic experiments

### Archived runs and settings

The 20 archived fits use an NVIDIA A100, float64, two hidden layers of width 512 and training seed 42. The nominal budget was 60 GPU minutes. The training, validation and test split is 26/6/8 trajectories; each fit was selected by clean validation trajectory MSE (physical units for FHN and L96-U, range-normalized for L96-M). The Green scores were calculated after selection. Update counts differ across fits. The selected clean FHN SPIN checkpoint was reached at 58.37 minutes in a 66.02-minute run. The three L96-U JODE-family runs with logs lack verified selected-checkpoint times.

- The [checkpoint table](synthetic/inputs/checkpoints.csv) records selected/final update, time, training record and weight availability for all 20 runs. All ten FHN weights and the two Lorenz–96 TS-JODE weights are included. Predictions and configurations are available for all 20 fits; eight Lorenz–96 weight files are unavailable.
- [Configuration snapshots and manifests](synthetic/inputs/) reproduce the archived per-run settings. Each model folder also contains `config.json`, `metrics.json`, `predictions.npz`, and a training history or log.
- [Training implementation and dependency setup](../analysis/fhn_lorenz96_seed42/shared/fhn/README.md), [time-scale estimator](../analysis/fhn_lorenz96_seed42/shared/fhn/data.py), [JODE and g-JODE runner](../analysis/fhn_lorenz96_seed42/shared/fhn/run.py), [standard Lorenz–96 training provenance](../analysis/fhn_lorenz96_seed42/lorenz96_standard/source/README.md), and [multiscale training provenance](../analysis/fhn_lorenz96_seed42/lorenz96_multiscale/README.md) document solver, scaling, initialization, losses and optimizer details.
- SPIN-ODE Stage 1 adapts the pinned [upstream implementation](https://github.com/pvvq/SPIN-ODE/blob/3010e2b991df5ab92091855a2164af0f49b577fb/nn_jax.py), using the [Kvaerno3 solver](https://docs.kidger.site/diffrax/api/solvers/ode_solvers/#diffrax.Kvaerno3). The original Stage 1 has additional derivative losses.
- The L96-M history quadrature labels differ between the saved configurations (58 and 1,078 nodes); the related runner computes the number of nodes from history length while recording a fixed value of 58. Exact deployed source and some checkpoint files are missing, so the supported path is replay of archived predictions. The FHN checkpoint replay matched saved Jacobians within 8e-13 in the original verification.

### Environment and commands

**CPU analysis environment (recorded by the supplement):** Python 3.12.16, NumPy 2.3.5, SciPy 1.18.1, Matplotlib 3.11.2. See [requirements.txt](synthetic/requirements.txt) and the [original verification logs](synthetic/verification/).

From a checkout of the manuscript experiment branch, use a Linux/macOS shell with Python 3.12:

```sh
python3.12 -m venv .venv-replay
source .venv-replay/bin/activate
python -m pip install -r reproducibility/synthetic/requirements.txt
python analysis/fhn_lorenz96_seed42/verify.py
python analysis/fhn_lorenz96_seed42/verify.py --green
python reproducibility/synthetic/scripts/replay.py analysis/fhn_lorenz96_seed42
```

Run `verify.py` with an optional condition name to check a subset. The replay wrapper runs the additional dense-path, row-replacement, directional and modal analyses and compares their outputs against compact reference CSVs. See the [supplement instructions](synthetic/README.md) for plot and table generation. The verification logs are from the original analysis, not a new training run.

**GPU training environment:** the FHN [setup script](../analysis/fhn_lorenz96_seed42/shared/fhn/setup_gpu.sh) requires Linux, Python 3.11 or 3.12 and a CUDA-compatible NVIDIA driver. It pins JAX 0.8.1 (CUDA 12 or 13), Flax 0.12.1, Diffrax 0.7.2, Optax 0.2.6, Equinox 0.13.4, Lineax 0.1.0, Optimistix 0.1.0, Orbax Checkpoint 0.11.30, Einops 0.8.2 and PyTorch 2.8.0 CPU (upstream SPIN import). NumPy and SciPy are unpinned in that setup recipe. The standard Lorenz–96 TS-JODE deployment specifically recorded NumPy 2.4.6 and SciPy 1.17.1 with CUDA 13; see its source provenance above. A complete original package lock is unavailable for every historical fit.

```sh
cd analysis/fhn_lorenz96_seed42
python -m shared.fhn.run --noise 0 --model TS-JODE --plan
bash shared/fhn/setup_gpu.sh 13
shared/fhn/.venv/bin/python -m shared.fhn.run --noise 0 --model TS-JODE --check
shared/fhn/.venv/bin/python -m shared.fhn.run --noise 0 --model TS-JODE --output reproduced/fhn_noise00/TS-JODE
```

Use `--noise 0` or `5`, and `--model JODE`, `sJODE`, `gJODE`, `TS-JODE` or `SPIN-Stage1`. Time-limited retraining on different hardware may complete different numbers of updates.

### Dataset identities and evaluation

The source is [archive commit 088b629](https://github.com/alephzero-world/JacobianODE-with-green-function/tree/088b629d797e31f2349e89434dc33877a5d3e206), originally organized on `codex/paper-first-draft`. The [earlier GPU archive](https://github.com/alephzero-world/JacobianODE-with-green-function/tree/46e336f89d70397d3c9147cdbdb22b16fab77ae1/analysis) records training provenance. The [195-file SHA-256 inventory](synthetic/inputs/archive_hashes.csv) covers datasets, manifests, weights and predictions.

| Dataset directory | Dataset SHA-256 |
| --- | --- |
| `fhn_noise00` | `4051f680e5fd82f5552f8c1c20ebad3773992f768717e157326bf328dbaca7e2` |
| `fhn_noise05` | `69feb12d8c9dab305b9c91426ae20e082f04bfee1c12ffa07b09462245995ee2` |
| `lorenz96_standard` | `e824a325c3c90bd5b9ac986c6b0f905ad79dc34c142aa598d824d1ecdb88e44c` |
| `lorenz96_multiscale` | `6e5dce411e0ec20873eb75303336a919f198fa427c8cb08aa6fafc43a00a9599` |

Each system starts from 40 Gaussian initial states (independent coordinate standard deviation 0.2; data seed 20261114). FHN and L96-U use Radau with tolerances 1e-9 and 1e-11. L96-M uses RK4 at 0.0005 and saves every second step. Trajectory lengths are 1,201, 1,200 and 21,525; window strides are 25, 25 and 448. The 384 test windows per condition and sampled Jacobian states (9,608, 9,600 and 9,568) follow the manifests. The full-matrix comparison uses 24 shared starts per condition; zero-based origins are 100, 500, 900 for FHN/L96-U and 0, 10,662, 21,324 for L96-M. The [archive verifier](../analysis/fhn_lorenz96_seed42/verify.py) and [multiscale evaluator](../analysis/fhn_lorenz96_seed42/lorenz96_multiscale/analyze_green_all_steps.py) implement the archived protocols. The native L96-M CSV reports fractions; combined CSVs report percentages. The supplement uses a dense DOP853 path and Magnus updates for the primary FHN response analysis. Its `dense_paths.csv` should be used for those results, including the noisy g-JODE 200-step value.

### Manuscript source map (first-draft numbering)

| Output | Input files in `synthetic/inputs/` | Reproduction program |
| --- | --- | --- |
| Figure 2 | `fhn_geometry.json`, clean manifest | `figures.py`, `audit.py` |
| Figure 3; Tables B.3/B.4 | `basic_metrics.csv`, benchmark predictions, `rows.csv` | archive `verify.py`, `audit.py` |
| Table 1 | `basic_metrics.csv`, `green_all_horizons.csv` | archive `verify.py`, `tables.py` |
| Figure 4; Tables B.1/B.2 | `phase_starts.npz`, FHN weights, `directions.csv`, `regimes.csv` | `fhn_modes.py` |
| Figure 5; Figure B.1; Table C.5 | `dense_paths.csv`, `green_all_horizons.csv` | `fhn_path_check.py`, archive `verify.py` |
| Figure 6 | `swaps.csv`, `dense_paths.csv` | `fhn_path_check.py` |
| Table B.5 | `green_all_horizons.csv`, `dense_paths.csv` | `tables.py` |
| Figure 7; Table C.2 | `endpoint.csv` | `audit.py` |
| Tables C.1/C.3 | L96-M dataset, predictions, `lorenz_origin_groups.csv` | `audit.py` |
| Tables C.4/D.1/D.2 | L96-U predictions, `lorenz_modes.csv`, `checkpoints.csv`, `archive_hashes.csv` | `lorenz_modes.py`, `audit.py` |

The supplement preserves the first-draft analysis. Figure and table numbering can change when the final manuscript is assembled.

## ECoG

The [ECoG index](../ecog/README.md) identifies datasets, saved reports, source revisions and missing archives. Model settings are in [the experiment configs](../ecog/code/experiments/exp_ecog_jode/configs/), the [model implementation](../ecog/code/experiments/exp_ecog_jode/core.py) and the [training and forecast-baseline implementation](../ecog/code/experiments/exp_ecog_jode/run.py). The sleep comparison uses the [stage analysis](../ecog/analysis/h1_green_rollout_h1_figures_subset8/source_snapshot/RUN_ECOG_GREEN_STAGE_COMPARISON.py). TS-JODE's IOI run settings and selected update 94 are recorded in [its run report and config](../ecog/analysis/ioi-tsjode-4c2c790/).

The four common architectures use seed 42, two width-256 SiLU layers, 75 observed and 50 predicted samples at 250 Hz and validation-selected weights. IOI and sleep-state splits are distinct. The separate TS-JODE IOI run used width 512 and different optimization settings. The ECoG records do not contain a complete pinned package-version list. The following is a dependency setup based on the archived imports; it is not an exact original environment lock.

```sh
python3 -m venv .venv-ecog
source .venv-ecog/bin/activate
python -m pip install numpy scipy matplotlib h5py optax 'jax[cuda12]'
cd ecog
python RUN_ECOG_GJODE_MATCHED.py --help
python RUN_H1_FOUR_METHOD_FINAL.py --help
python RUN_IOI_FOUR_METHOD_FIGURES.py --help
```

The matched GPU run uses the input MAT files and follows the [matched runbook](../ecog/GJODE_ECOG_RUNBOOK.md). With the required MAT exports in the manifest directories:

```sh
python RUN_ECOG_GJODE_MATCHED.py inspect --device cpu --output-root reproduced/matched
python RUN_ECOG_GJODE_MATCHED.py preflight --device gpu --output-root reproduced/matched
python RUN_ECOG_GJODE_MATCHED.py train --device gpu --output-root reproduced/matched --resume
```

The processed ECoG MAT inputs and historical checkpoint/recovery folders are not bundled in this public repository. Retrieve the accessible pinned inputs and obtain collaborator-held archives as described in the ECoG index before running figure builders. Use their explicit input flags and a new `--output-root`. The stored summary CSVs, stage matrices and figures are available directly for inspection. The numerical evaluation is model-derived and has no measured ground-truth Jacobian or perturbation response.
