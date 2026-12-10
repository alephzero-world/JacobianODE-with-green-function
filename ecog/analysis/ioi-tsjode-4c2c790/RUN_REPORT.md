# IOI TS-JODE GPU run

Source branch: `codex/ecog-ioi-tsjode-prep`; source commit: `4c2c790ee7a59d79889a6db1d5aaed6e4cefbe7c`.
Device: NVIDIA A100-PCIE-40GB; JAX float64. Input: 18 normalized IOI intervals, each 500 samples x 16 channels at 250 Hz. Source-group split: 12 train, 3 validation, 3 test intervals. Evaluation uses 12 nonoverlapping 125-sample test windows, 75 warmup and 50 forecast samples.

A two-update pilot completed before the 600-update main run. All saved predictions, rollout values, and Jacobian arrays were checked for finite values. The main run completed 600 updates in 102.85 training seconds and selected the step-94 checkpoint by lowest validation clean-state MSE (0.02185256). The final-step validation MSE was 0.02757147; this rise suggests overfitting, so use `best_params.npz` rather than the step-600 checkpoint.

For the selected checkpoint, test future-window MSE is 0.02437220 and test rollout MSE is 0.01308773 in train-normalized channel units. The Jacobian entry RMS is 2.306 per second; off-diagonal entry RMS is 2.218 per second. These are Jacobian magnitudes, not Jacobian errors: ECoG has no ground-truth Jacobian. This model has a 512 x 512 SiLU hidden network, so direct architecture comparisons must account for differences from earlier 256 x 256 models.

`main/` has the selected weights, checkpoint series, full validation history, metrics, scaling report, test predictions, Jacobians, and vector field. `pilot/` has analogous diagnostic files. The 600-step run did not numerically diverge, but validation error rose and fluctuated after step 94. This report does not claim TS-JODE is better than other architectures.
