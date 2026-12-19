# Final manuscript revision — experiment evidence

The revised FHN/Lorenz–96 and ECoG section packages supply the final figures and reported results. The original first-draft GPU archive remains available. The final paper emphasizes when local Jacobian accuracy and finite-time Green-response accuracy disagree, and the limits of interpreting responses from observational ECoG.

| Revision | Reader entry point | Available evidence |
| --- | --- | --- |
| FHN repeated row intervention | [15 GPU checkpoints and run records](../../analysis/fhn_clean_20min_repeats/) | [Reconstructed numerical replay and final figures](synthetic/README.md) |
| Lorenz–96 reference check | [Source and numerical replay](synthetic/README.md#lorenz96-reference-path-check) | [Reference and ranking CSV](synthetic/results/lorenz_reference.csv) |
| Published original benchmark comparison | [12D comparison protocol](synthetic/README.md#comparison-with-eisen-et-al) | [Published and saved-GPU-fit metrics](synthetic/results/eisen_l96_comparison.csv) |
| ECoG local action and Green contrast | [Methods, figures and inputs](ecog/README.md) | [Reported action table and 200-ms omission replay](ecog/results/) |

The final revision ZIPs contained typeset sections and figure files, with no new analysis program or raw per-run outcome archive. The reproduction programs in this directory implement the documented final Methods using the existing code and available data. The copied author figures are the actual manuscript figures. Recomputed CSVs and values transcribed from the manuscript are identified separately. No new GPU training was performed.

The original [benchmark provenance and environment guide](../README.md) and [first-draft analysis supplement](../synthetic/README.md) retain the original run configurations, hashes, dependency versions and reproduction results. The revised diagnostics augment those archived experiments.
