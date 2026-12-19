# Clean FHN five-seed row-intervention study

The final manuscript uses 15 previously trained GPU models to check row sensitivity in clean, non-divergent fits. The three models are JODE, sJODE and g-JODE with seeds 42–46. Each run has a nominal 20-minute budget. The last checkpoint at or before 1,200 seconds is selected, independent of validation rank. The earlier 60-minute seed-42 benchmark remains a separate comparison.

| Architecture | Archived checkpoints and configurations |
| --- | --- |
| JODE | [Seeds 42–46](JODE/) |
| sJODE | [Seeds 42–46](sJODE/) |
| g-JODE | [Seeds 42–46](gJODE/) |

Each seed folder contains the original run configuration, history, metrics, status, full checkpoint index and the single `selected_params.npz` file used for this comparison. [checkpoint_selection.csv](checkpoint_selection.csv) maps each checkpoint to its original step, elapsed seconds and SHA-256. All 15 hashes and last-within-budget indices were checked. The original `metrics.json` can refer to a different validation-selected checkpoint; it is a historical training record. Other checkpoint-index entries represent weights not included here.

## Training provenance

The source was the [fixed20 GPU archive](https://github.com/leDecadent/Applied-mathematics/tree/42acbe239c8b888c2013cfec8cfcf5928e8082df) on `codex/fhn-fixed20-four-models`. The [original launcher snapshots](source/) and the [historical batch command](source/RUN_FOUR_MODEL_FIXED20_P50.sh) are supplied for inspection. That script retains deployment-machine paths and also trained the fourth architecture, gsJODE, which is outside the final row-intervention comparison. Full historical retraining requires the pinned upstream checkout's shared helper modules and a local GPU environment; the standalone snapshots depend on those modules. The primary [GPU environment recipe](../fhn_lorenz96_seed42/shared/fhn/README.md) documents the common dependency stack. A complete original package lock for each 20-minute fit was unavailable.

The [clean dataset](../fhn_lorenz96_seed42/fhn_noise00/data/) is byte-identical to the recorded training dataset. No duplicate data archive is needed.

## Replay on CPU

The [row-intervention program](replay_row_interventions.py) reconstructs the final manuscript's evaluation from the original weights and fixed/phase-balanced reference states. It uses dense DOP853 reference trajectories, fourth-order Magnus updates and the original analytic FHN Jacobian. The program evaluates the two corrected rows separately at every integration node. It reports the physical pooled and range-scaled errors, row share and unsigned response sensitivity. It is a reconstruction of the final Methods, not the authors' original new analysis script, which was not supplied in the final LaTeX ZIP.

From the repository root with NumPy and SciPy installed:

```sh
python analysis/fhn_clean_20min_repeats/replay_row_interventions.py --horizons 5 10 --substeps 32 64 --output replay/fhn_fixed.csv
python analysis/fhn_clean_20min_repeats/replay_row_interventions.py --cohort balanced --horizons 5 10 --substeps 32 64 --output replay/fhn_balanced.csv
python analysis/fhn_clean_20min_repeats/replay_row_interventions.py --horizons 200 --substeps 32 64 --output replay/fhn_repeats_200.csv
python analysis/fhn_clean_20min_repeats/replay_row_interventions.py --study primary --horizons 5 200 --substeps 32 64 --output replay/fhn_primary_rows.csv
```

Use a fresh output file for each command. For the final results, numerical refinement is used to distinguish a paired decrease from integration error. The fixed cohort has 24 origins, the balanced cohort has 192 origins. The repeat-study row shares use the 9,496 states remaining after the first 14 samples of each test path.

See [final revision results and verification scope](../../reproducibility/final_revision/synthetic/README.md).
