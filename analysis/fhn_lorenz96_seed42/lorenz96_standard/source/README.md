# Standard Lorenz-96 training provenance

The archive preserves each run’s configuration, training record and predictions. The branch can replay the saved results without training dependencies. The historical GPU launchers remain in local deployment bundles with their original dependency trees. The source records below document where each training run came from. [Replay and model archives](../README.md)

## JODE, sJODE and gJODE

The December 6 clean-paper deployment used `RUN_LORENZ96_CLEAN_PAPER_60MIN.py`. Jobs 1, 2 and 3 selected JODE, sJODE and gJODE. It passed the standard dataset and the paper-style training options to `RUN_FHN_GPU_PILOT.py`. The local overlay bundle `lorenz96-clean-paper-512-20261206.tar.gz` has SHA-256 `04152ac94f5f91ffe8e7294999d4af4ff04116d0e10777b899d126eeddbf59e4`. The full remote code revision was not captured in the run configs. [JODE config](../JODE/config.json) · [sJODE config](../sJODE/config.json) · [gJODE config](../gJODE/config.json)

## TS-JODE

The saved deployment workflow used `RUN_LORENZ96_CLEAN_PAPER_60MIN.py --job 2 --tau-rms` with a standard-data directory and a separate output directory. The local workflow bundle `lorenz96-rms-vast-37345.tgz` has SHA-256 `79262ffa893c6df9ea65afd960091b2478cc9fcd8cd35ed3a77e7ef5023cb8b8`. Its recorded environment used JAX 0.8.1 with CUDA 13, Flax 0.12.1, Optax 0.2.6, Orbax Checkpoint 0.11.30, NumPy 2.4.6 and SciPy 1.17.1. [TS-JODE config](../TS-JODE/config.json) · [Fitted time scales](../TS-JODE/scaling.json) · [Selected weights](../TS-JODE/best_params.npz)

## SPIN Stage 1

The original config records the SPIN-ODE v1.0.0 implementation with 512×512 layers, fixed-rate Adam and Kvaerno3. The Lorenz training arm used `benchmark="lorenz96"` and `arm="spin_stage1"`. The local base bundle was `fhn-spin-lorenz96-60min-code-20261206.tar.gz`, with SHA-256 `acdbcf011b0c16382e7258e6f45d5c53ef7204fdc29f64b2949cba7af3d7b8c3`. The exact standalone remote command and selected weights were unavailable. [SPIN config](../SPIN-Stage1/config.json) · [Pinned upstream code](https://github.com/pvvq/SPIN-ODE/tree/3010e2b991df5ab92091855a2164af0f49b577fb)
