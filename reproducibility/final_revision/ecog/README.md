# ECoG final-revision diagnostics

The revised sections separate forecasting, local consistency with observed velocity changes, and model-implied Green responses. The two new analyses test full and diagonal-only Jacobian action against zero action and assess the NREM-like/REM-like Green contrasts under interval omission. See the [ECoG archive](../../../ecog/README.md) for datasets, training configurations and old results.

## Available results

The [sleep action medians](results/sleep_action_reported_medians.csv) are transcribed from the final manuscript's `tab:sleep-jacobian-action`. They are interval medians of percent reduction in raw residual MSE relative to zero action at lags of 4, 8 and 16 ms. In particular, g-JODE's median full-action scores were −0.927%, −1.045% and −1.684%. They are the paper's reported values, not independently recomputed values in this repository.

The [sleep Green interval metrics](results/200ms_green_interval_metrics.csv) and [200-ms omission results](results/200ms_green_omissions.csv) were regenerated from the public saved [eight-interval summaries](../../../ecog/analysis/final_hypothesis1_h1_four_methods/green_interval_summary.csv). The NREM-like/REM-like ratios of off-diagonal energy and effective receiver count exceed 1 in all 100 model/omission rows (four models, each with the full sample, eight single-interval omissions, and sixteen paired omissions). These are descriptive robustness checks across the selected intervals.

The [final figures](figures/) are the supplied manuscript panels. They include the IOI forecast/action/energy comparison, sleep forecast, channel energy, contrast matrix, electrode Circos contrast, IOI panel selection, sleep action/direction diagnostic, and multihorizon Green sensitivity plot.

## Replay instructions

The [CPU replay program](replay_sleep_diagnostics.py) implements the revised Methods from the supplied LaTeX and reuses the original Green-response integration code. It distinguishes the observed-velocity action check from the forecast baseline. From the repository root:

```sh
python reproducibility/final_revision/ecog/replay_sleep_diagnostics.py --interval-summary ecog/analysis/final_hypothesis1_h1_four_methods/green_interval_summary.csv --output replay/sleep_200ms
```

This command requires NumPy and SciPy and reproduces the public 200-ms subset. It was run with Python 3.11.9, NumPy 2.4.6 and SciPy 1.17.1.

To regenerate the full action, direction and four-horizon calculations, provide a CSV with columns `model,stage,interval,arm_root`, one row per model and interval, pointing to the original validation-selected arm output directories. Each needs `predictions.npz` (`test_true`), `dynamics.npz` (`test_physical_J`, `channels`, `training_channel_range`, `time_seconds`) and `dynamics_metadata.json`. The program uses 119 common start positions per 125-point window, no differences across window boundaries, central-difference velocities, integrated Jacobian actions at three lags, uncentered SVD of range-scaled increments, and matched 38 starts at the four Green horizons. Relative paths in the manifest are resolved from the manifest directory.

```sh
python reproducibility/final_revision/ecog/replay_sleep_diagnostics.py --manifest sleep_runs.csv --output replay/sleep_full
```

The final LaTeX package did not include the collaborators' full saved prediction/dynamics archives or the original new postprocessing scripts. The public ECoG archive contains the 200-ms aggregate data and the older code, but the full local action and four-horizon calculations require these additional artifacts. Consequently, the action medians and the full multihorizon figure are retained as reported results pending access to the required sources. The reconstruction has been executed only for the public 200-ms summary; the full-array branch is documented for when the inputs are available. The input archive is not redistributed here.
