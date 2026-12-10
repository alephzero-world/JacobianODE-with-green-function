# gJODE matched ECoG runbook

This adds the missing fourth model, **gJODE**: Green velocity rollout with an
unscaled Jacobian head.  The previous ECoG `green_rollout` arm is retained and
means **gsJODE** (`output_only` scaling).

## Matched jobs

- IOI: all 18 intervals, grouped by the same six source segments and split
  4/1/1 sources into train/validation/test.
- H1: independent models for NREM 01--04 and REM 01--03 plus REM 18.
- The MAT inputs, anti-alias downsampling to 250 Hz, optional filters (all off),
  train-only mean/range normalization, 0.5-second windows, warmup, seed 42,
  optimizer, loop loss, clipping and Green RK3/8 rollout are unchanged.
- Only the Green Jacobian scaling changes from `output_only` to `none`.

## Vast.ai commands

From the repository root, after checking out the exact pushed commit:

```bash
export ECOG_SOURCE_COMMIT="$(git rev-parse HEAD)"
PY=code/.venv-ecog-jode/bin/python
OUT=/workspace/ecog-gjode-matched

$PY -u RUN_ECOG_GJODE_MATCHED.py inspect \
  --device cpu --output-root "$OUT"

$PY -u RUN_ECOG_GJODE_MATCHED.py preflight \
  --device gpu --output-root "$OUT"

$PY -u RUN_ECOG_GJODE_MATCHED.py train \
  --device gpu --output-root "$OUT" --resume
```

The preflight compiles and checks one IOI and one H1 batch, including free Green
rollout and one optimizer update.  Training then runs the IOI panel followed by
the eight H1 interval models.  Any failure stops the batch.  Rerun with
`--resume` to skip completed jobs.

Expected training artifacts are under `seed-42/gjode/` for every job and include
`history.csv`, `metrics.json`, `predictions.npz`, `dynamics.npz`, checkpoints,
progress/status files and exact source/data provenance.
