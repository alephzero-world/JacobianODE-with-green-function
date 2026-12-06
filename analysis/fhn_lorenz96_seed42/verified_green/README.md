# Green relative error: independently recomputed 1–200 steps

The plots cover FHN 0%, FHN 5%, and the standard 12-dimensional Lorenz-96 dataset. The earlier `clean-paper` Lorenz plot is **not** the separate 20× multiscale benchmark. The completed 20× TS-JODE run and its all-step plot are in the [multiscale report](../lorenz96_multiscale/README.md).

For each dataset, the actual NPZ SHA-256 is checked against every model's recorded `data_sha256`. The train/validation/test IDs are taken from that NPZ (26/6/8 trajectories). The saved test Jacobian states, true Jacobians, true rollout values, and true windows are checked for exact equality between models. See `dataset_audit.json`. These checks establish matched recorded data and saved test references, not identical model initialization, optimization, or training duration.

All models use the same physical-coordinate definition at horizon h: `100 * sqrt(sum ||G_pred - G_true||_F^2) / sqrt(sum ||G_true||_F^2)`, summed over 24 origins: time indices 100, 500, 900 on each of the 8 test trajectories. The Jacobians are evaluated at recorded true test states; neighboring sample Jacobians are linearly interpolated. The Green equation is propagated using midpoint matrix exponentials with 32 subdivisions per sample interval. All 200 horizons are calculated, not interpolated from seven points. The logarithmic plots include a 100% guide.

The earlier seven-point clean-paper figure used different origins, normalized coordinates, aggregation, and integrator; its values cannot be directly compared to these plots. For the FHN 5% TS-JODE and gJODE curves, comparing 32 against 64 subdivisions changed the relative-error values by at most 0.18% and 0.20% relative, respectively, over the 200 horizons.

Run `python recompute_green.py` in this directory after installing numpy, scipy and matplotlib. `green_all_steps.csv` contains all 3000 model-step values; `dataset_audit.json` contains hashes and split IDs. `fhn05_ts_jode/runs/TS-JODE` in the parent directory contains the FHN 5% TS-JODE source run.

The past FHN 0% TS-JODE and sJODE used different initialization correction conditions. The graphs should not be interpreted as an isolated measurement of time scaling.
