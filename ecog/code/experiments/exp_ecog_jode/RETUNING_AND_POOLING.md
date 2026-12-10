# ECoG normalization, preprocessing ablations, and pooled models

## Coordinate convention

With train-only channel mean `mu` and range `d`, the model coordinate is
`z = diag(d)^-1 (x - mu)`. Validation and test data never contribute to
`mu` or `d`. Saved predictions and vector fields are converted back to ECoG
units. Saved `physical_J` uses

`J_x = diag(d) J_z diag(d)^-1`.

For output-only sODE, the physical definition remains `J_x = diag(d) A(z)`.
Consequently its normalized-coordinate ODE uses `J_z = A(z) diag(d)`.

## Preprocessing ablation

Each transform is applied independently inside each exported 4-second epoch,
before polyphase downsampling. The five matched conditions are raw, CAR only,
60/120-Hz notch only, 0.5--45-Hz band-pass only, and all three transforms.

```bash
python -u RUN_ECOG_PREPROCESSING_ABLATION.py \
  --device gpu --stage REM --interval 18 \
  --output-root /workspace/ecog-preprocessing-ablation
```

Filter frequencies and order are ordinary JSON fields in the base config.

## Pooled and unpooled training

The pooled REM and pooled NREM models are independent and are stored in
`pooled/REM` and `pooled/NREM`. Pooled splitting is by consensus interval, so
epochs from an interval cannot cross train/validation/test boundaries.
Unpooled models retain chronological epoch splitting inside each interval.

```bash
python -u RUN_ECOG_POOLED_AND_UNPOOLED.py \
  --device gpu --mode both \
  --output-root /workspace/ecog-pooled-and-unpooled
```

Use `--mode pooled` to train only the two pooled models, or `--mode unpooled`
to train only the 26 interval-specific models. Pass `--config` after the
REM18 retuning sweep to propagate the selected training hyperparameters.
