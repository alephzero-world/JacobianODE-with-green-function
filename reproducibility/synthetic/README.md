# Synthetic analysis supplement

Source: Jihyoung Lee’s first-draft FHN and Lorenz–96 analysis package. The Python programs, compact inputs, generated figures and tables, and original verification logs are preserved here.

## Regenerate the figures and tables offline

This step is optional. From the root, with a Python 3.12 environment, run

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/figures.py
python scripts/tables.py
```

Both scripts use `inputs/` and overwrite only generated panels or table bodies. Seven PDFs and ten table bodies are generated. The recorded environment was Python 3.12.16, NumPy 2.3.5, SciPy 1.18.1 and Matplotlib 3.11.2. The archive verifier itself supports Python 3.11 or later. Use the tested environment for the supplement if possible.

## Reproduce the numerical analysis from the archive

The original benchmark source is the pinned [archive revision](https://github.com/alephzero-world/JacobianODE-with-green-function/tree/088b629d797e31f2349e89434dc33877a5d3e206/analysis/fhn_lorenz96_seed42). In this repository, the benchmark is included alongside this supplement. From the repository root:

```sh
cd reproducibility/synthetic
python scripts/replay.py ../../analysis/fhn_lorenz96_seed42
```

For the individual checks below, use `BENCH` and `WORK` as absolute paths to the benchmark directory and a fresh working directory.

The wrapper checks the pinned inputs, runs the archive's full verifier, repeats its standalone multiscale calculation, recomputes the supplements, and compares the eleven generated CSVs to the supplied files. It uses a fresh output directory and leaves the manuscript inputs intact. Omit `--out` for temporary output. Run with Python assertions enabled. The wrapper uses one numerical thread per library and completes on CPU. Different BLAS implementations can introduce small differences in the last digits. The archive checks keep their native tolerances. The additional cross-platform comparison of derived CSVs uses relative tolerance 2e-7 and absolute tolerance 1e-8, after the individual scientific checks.

For selected archive checks, with the Python environment activated and BENCH set as above, use

```sh
(
  cd "$BENCH"
  python verify.py
  python verify.py --green
  python verify.py fhn_noise00 fhn_noise05 --green
  python verify.py lorenz96_multiscale --green
  python lorenz96_multiscale/analyze_green_all_steps.py lorenz96_multiscale replay/lorenz96_multiscale
)
```

The two condition-specific calls are subsets of the complete run. The last command creates a CSV, a PNG and an SVG under the specified replay directory. Its native relative errors are fractions. The unified table reports percentages. The wrapper checks the conversion for all 1,000 multiscale values and compares entry MAE at seven horizons for all five models.

### What was checked

The manuscript used the complete CPU checks with and without `--green`, the standalone multiscale replay, and the supplemental programs. The authoring logs are in [verification/](verification/). Each supplemental command below accepts the benchmark root followed by a destination directory, for example `python scripts/fhn_modes.py "$BENCH" "$WORK/modes"`. Providing a destination keeps the bundled input files unchanged.

| Program | Calculation and compact results |
|---|---|
| [audit.py](scripts/audit.py) | Checks 195 SHA-256 digests, configuration copies, checkpoint records, the phase-portrait input, noise and output scaling. Recomputes physical row and entry RMSE, error shares, 12 empirical time scales, 35 endpoint records, the L96-M identity baseline and the 100- and 200-step L96-M errors grouped by start index. Writes rows, checkpoints, rank_counts, endpoint and lorenz_origin_groups CSVs. |
| [fhn_modes.py](scripts/fhn_modes.py) | Restores all ten FHN fields, checks their values against saved matrices, tests the reference solution, computes 120 direction scores and repeats at half resolution. Writes directions, refinement and regimes CSVs. |
| [fhn_path_check.py](scripts/fhn_path_check.py) | Compares interpolation with dense DOP853 reference paths at the same 24 origins. Repeats two row replacements for noisy gJODE and all ten fits at 32 and 64 subdivisions. Writes swaps and dense_paths CSVs. |
| [lorenz_modes.py](scripts/lorenz_modes.py) | Forms common stable real subspaces, checks physical scores at seven horizons and evaluates range-scaled modal errors on the standard ring. Writes lorenz_modes.csv. |
| [replay.py](scripts/replay.py) | Runs the full workflow above with the archive verifier and checks the results against the compact files. |

### Input provenance and conventions

- [archive_hashes.csv](inputs/archive_hashes.csv) gives every pinned path, size, SHA-256 and Git blob ID beneath the benchmark root. At preparation time, each object was matched to the Git tree at the stated commit. The four subdirectories of `inputs/` contain the original data manifests and the five run configurations, renamed by model. Paths inside configuration files refer to the original training environment. The replay programs use the supplied benchmark root.
- `fhn_geometry.json` contains the exact initial state and duration for the phase portrait, taken from test trajectory 9 at saved sample 100. The plot integrates the analytic vector field to the time of sample 210. The audit verifies that state and duration against the pinned data.
- `basic_metrics.csv`, `green_all_horizons.csv` and `green_key_horizons.csv` are exact copies from the benchmark root. `green_endpoint_diagnostics.csv` comes from `lorenz96_multiscale/results/`. SPIN denotes SPIN-ODE Stage 1. The native FHN direction tables in each `results/green_fast_slow.csv` contain only JODE, sJODE and gJODE.
- The primary FHN full-matrix scores are the refined `fine_pct` values in `dense_paths.csv`. The appendix retains the archived interpolation for comparison. The directional zero-response comparator equals the mean true gain in `directions.csv`. `lorenz_origin_groups.csv` records the L96-M equal-origin relative error for initial and later starts from the saved paths.
- `phase_starts.npz` is the exact compact evaluation input from the team's frozen FHN reference files. It contains the phase-balanced starts, clean states, range diagonal, time step, unused initial conditions and the three reference endpoints for 192 original and 192 unused candidates. The original states and ranges came from the earlier GPU reference arrays and the unused states from the team's fresh-trajectory reference. Using those evaluation positions does not introduce any earlier fitted models. `classifier.json` records the training-only mixture and cutoffs. The supplement validates the clean test starts against the pinned data, the unused initial draws against their seed, the regime counts, and the saved transfer matrices against a refined solve. It conditions on the frozen starts, without refitting the classifier.
- `rows_reference.csv`, `directional_reference.csv` and `swap_reference.csv` are the team's FHN component, five-model direction and row-replacement controls. The FHN numerics adapt the team's `evaluate_spin_directions.py` and `reanalyze_fhn_breakdowns.py`. The two pinned TS-JODE prediction files were byte-matched to the supplemental inputs. The 120 scores are recomputed from weights rather than copied from the controls. The extra dense-path analysis and Lorenz subspace and alignment checks are manuscript diagnostics.
- Test Jacobians use the true states. Full Green matrices describe linearized propagation along common clean paths. The 24-origin errors, phase-balanced directional errors and free state forecasts answer distinct questions. None directly evaluates a finite perturbation of the learned predictor. The parent reproducibility guide maps the first-draft figures and tables to their inputs.

### Scope of reproduction

The archive contains one GPU training seed per configuration, with differing update counts under a nominal 60-minute budget. The selected clean FHN SPIN checkpoint was reached at 58.37 minutes in a 66.02-minute run. All FHN weights are available. In both Lorenz–96 conditions only TS-JODE retains selected weights. The exact deployed training source and the multiscale anchor node count remain unresolved. Replay establishes the computations from saved outputs and the independent FHN checkpoint checks. It cannot reproduce all GPU training runs from source, isolate initialization from output scaling, or establish causation for the noisy gJODE response.
