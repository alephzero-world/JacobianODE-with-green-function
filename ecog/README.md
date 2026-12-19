# Macaque ECoG experiments

For the final manuscript revision, see [held-out sleep Jacobian-action and response sensitivity diagnostics](../reproducibility/final_revision/ecog/README.md). The new action comparison found little improvement relative to zero action, so the Green summaries are descriptive model-implied responses.

| Study | Saved results |
|---|---|
| NREM-like and REM-like comparison | [Four-method report](analysis/final_hypothesis1_h1_four_methods/README.md) · [Predictive metrics by interval](analysis/final_hypothesis1_h1_four_methods/predictive_performance.csv) · [Green summary](analysis/final_hypothesis1_h1_four_methods/green_stage_summary.csv) · [Stage figures](analysis/final_hypothesis1_h1_four_methods/stage_comparison) · [Circos figures](analysis/final_hypothesis1_h1_four_methods/circos_v07) |
| IOI panel | [Four-method report](analysis/final_hypothesis2_ioi_four_methods/README.md) · [Test results by interval](analysis/final_hypothesis2_ioi_four_methods/interval_test_mse.csv) · [Green figures and data](analysis/final_hypothesis2_ioi_four_methods/green_response) |
| IOI TS-JODE exploratory run | [Completed GPU run](analysis/ioi-tsjode-4c2c790/RUN_REPORT.md) · [Main-run metrics](analysis/ioi-tsjode-4c2c790/main/metrics.json) · [Channel timescales](data/IOI_TSJODE_seed20261129/channel_effective_transition_times.csv) |

The sleep-stage comparison uses four intervals per condition and seed 42. The stage labels are provisional ECoG spectral classifications. The Green analysis estimates 0.2-second response energies from physical-channel Jacobians using unit channel perturbations, midpoint matrix exponentials and a 0.1-second origin stride. The stage summary has higher off-diagonal spread and effective channel counts in NREM-like intervals for all four methods. The direction of the total-energy difference depends on the method. These are descriptive model-derived responses.

IOI uses one grouped split and three nonoverlapping 2-second test segments from a single held-out source interval, which include the twelve half-second windows. The separate TS-JODE run used a wider network and different training settings.

See the [ECoG reproducibility instructions](../reproducibility/README.md#ecog) for the available artifacts, dependency setup and input requirements. ECoG has no measured ground-truth Jacobian or perturbation response in these experiments.

## Source and inputs

- Run the ECoG scripts from this `ecog/` directory. Use NumPy, SciPy and Matplotlib for postprocessing. The ECoG data loader also needs h5py, and training uses JAX and Optax. [Matched gJODE GPU runbook](GJODE_ECOG_RUNBOOK.md) · [IOI export and split](IOI_PANEL_README.md) · [Training code and configs](code/experiments/exp_ecog_jode) · [Green postprocessing code](code/experiments/exp_ecog_green)
- The [sleep epoch manifest](data/H1_4s_Epochs_20261128_153821/H1_epoch_manifest.csv) and [IOI panel manifest](data/IOI_2s_Panel_seed20261129/IOI_panel_manifest.csv) identify the processed inputs. Retrieve the MAT inputs from the pinned source into the corresponding `data/` directories for training. [Sleep epoch inputs](https://github.com/leDecadent/Applied-mathematics/tree/b32bae3ddd249e630785ca045fd8bfd2298a5c00/data/H1_4s_Epochs_20261128_153821) · [IOI panel inputs](https://github.com/leDecadent/Applied-mathematics/tree/b32bae3ddd249e630785ca045fd8bfd2298a5c00/data/IOI_2s_Panel_seed20261129)
- The [sleep figure builder](RUN_H1_FOUR_METHOD_FINAL.py) needs the legacy subset and REM18 archives, legacy Green results, the sgJODE interval outputs, and the matched gJODE H1 recovery outputs. The [IOI figure builder](RUN_IOI_FOUR_METHOD_FIGURES.py) needs the [original three-method runs](https://github.com/leDecadent/Applied-mathematics/tree/b32bae3ddd249e630785ca045fd8bfd2298a5c00/analysis/ioi_green_rollout/ioi-panel-main-404144a) and the matched gJODE `IOI_panel` recovery outputs. The legacy archives and gJODE recovery folders require the collaborators’ copies. Use the builders’ `--help` options to supply local paths. Some saved configs retain paths from the source machines.
- The TS-JODE IOI result folder here contains the saved configs, histories, metrics and scaling summaries. Find the training recipe, weights and prediction arrays in the [pinned TS-JODE source](https://github.com/leDecadent/Applied-mathematics/tree/6b86b4b2c1d7d3c91158b8d12d6388f3468960bd). The completed run report has the latest training status.

## Source revisions

The Green postprocessing code uses the NumPy trapezoidal integration API available in the installed version. The imported results and figures retain their source contents.

| Source | Role |
|---|---|
| [`codex/ecog-gjode-matched`](https://github.com/leDecadent/Applied-mathematics/tree/b32bae3ddd249e630785ca045fd8bfd2298a5c00) | Four-method reports, source and manifests |
| [`Macaque-ECoG-Preliminary`](https://github.com/leDecadent/Applied-mathematics/tree/a7a1fe4fe0c8c7a265dec6c98ec8be4caba8255a) | [Exploratory MATLAB sleep staging and timescales](matlab-preliminary) |
| [`codex/ecog-ioi-tsjode-prep`](https://github.com/leDecadent/Applied-mathematics/tree/6b86b4b2c1d7d3c91158b8d12d6388f3468960bd) | Supplemental IOI TS-JODE |
| [`codex/ecog-jode-output-scaling`](https://github.com/leDecadent/Applied-mathematics/tree/895605859f2a1b1705a7483ce2e2e33ab54da7fd) | Earlier sleep interval experiments |
| [`codex/ioi-panel-jode-prep`](https://github.com/leDecadent/Applied-mathematics/tree/ffbdb7d3d8527ffefdc15b2b20fed87426186c6a) and [`codex/ioi-panel-green-rollout`](https://github.com/leDecadent/Applied-mathematics/tree/88ab23d5516793d62e7ea69d2cd5ccc6c523f4a5) | Earlier IOI panel and rollout history |
