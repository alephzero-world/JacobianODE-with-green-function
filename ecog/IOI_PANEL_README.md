# IOI 16-channel, 18-interval JacobianODE panel

`EXPORT_IOI_PANEL.m` deterministically constructs this panel from the project
files `IOI_1106.mat`, `ranking_IOI1.mat`, `ECoG_128ch_session1.mat`, and the
saved QC result. The random seed is `20261129`.

- Sources: the six highest-ranked, non-overlapping 25-second IOI windows.
- Channels: the first 16 rows of `ranking_IOI1.ranking`, in ranking order.
- Sampling: 1000 Hz; every exported matrix is 16 x 2000.
- Sampling within a source: three random, mutually non-overlapping 2-second
  intervals on a 1-ms grid.
- Artifact definition: any `Q.autoReject` flag among these 16 channels or
  `Q.windowTable.ManualReject`, with a 0.5-second guard on both sides.
- `review` and `slowCandidate` are not treated as confirmed artifacts.

The generated data are under `data/IOI_2s_Panel_seed20261129`. The manifest
contains the source rank, original seconds, and 1-based source sample indices.

The JODE loader keeps all three children of one 25-second source in the same
split. With six independent source groups the deterministic split is four
train, one validation, and one test source, producing 48/12/12 half-second
windows after downsampling to 250 Hz.

The available arms are vanilla JODE, output-only sJODE, and output-only Green
rollout.  Green rollout uses the same channel state and learned Jacobian but
integrates the augmented dynamics `z'=u, u'=J_z(z)u` with RK4 3/8 x8.  Its
warmup velocity, normalization, optimizer, loop loss, split, and checkpoint
selection are matched to the other ECoG arms.

The rollout rule was ported from `RUN_FHN_GPU_PILOT.py` at
`origin/codex/lanmm-green-loss` commit `f37ef19`.  The upstream Green-loss and
output-point line-reset variants are intentionally not part of this matched
three-arm IOI comparison.

Inspect and check without full training:

```bash
python -u RUN_ECOG_JODE.py inspect \
  --config code/experiments/exp_ecog_jode/configs/ioi_panel.json

python -u RUN_ECOG_JODE.py check \
  --config code/experiments/exp_ecog_jode/configs/ioi_panel.json \
  --device gpu --arm all --output /workspace/ioi-panel-check
```

Main training:

```bash
ECOG_SOURCE_COMMIT=<commit> code/.venv-ecog-jode/bin/python -u \
  RUN_ECOG_JODE.py train \
  --config code/experiments/exp_ecog_jode/configs/ioi_panel.json \
  --device gpu --arm all --output /workspace/ioi-panel-main
```

The config uses the same train-only mean/range normalization and physical
Jacobian inverse transform as the REM/NREM experiments. CAR, notch, and
band-pass are disabled in the baseline but remain configurable in JSON. The
final retuned settings use `physical_update_clip_norm=0.1`, normalized loop
loss with `loop_weight=0.001`, and 360 teacher-forcing optimizer steps. There
are six updates per epoch for this panel, so 360 steps preserves the roughly
60-epoch teacher-forcing duration used by the final REM/NREM runs.
