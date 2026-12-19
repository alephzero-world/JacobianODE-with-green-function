# FHN and Lorenz–96 final revision

The original 60-minute fits and final 20-minute repeated study are distinct. The repeated study tests JODE, sJODE and g-JODE on the clean FHN system with five independent seeds per model. The final analysis uses the archived [15 selected checkpoints](../../../analysis/fhn_clean_20min_repeats/), not a new GPU training run.

## FHN row intervention

The [CPU replay instructions](../../../analysis/fhn_clean_20min_repeats/README.md) reconstruct the paired row replacement calculations from saved weights. The [fixed-origin 5/10-step output](results/fhn_fixed_5_10.csv) was computed with 32 and 64 Magnus subdivisions and the [phase-balanced 5/10-step output](results/fhn_balanced_5_10.csv) with 32 subdivisions. The first five-step comparison reproduced the reported median physical errors at fixed origins to the paper's printed precision (JODE 9.48 to 7.90%, sJODE 9.00 to 8.13%, g-JODE 6.87 to 4.66%). All 15 repeated fits improved at 5 and 10 steps on the fixed origins. At ten steps on the phase-balanced origins, all 15 worsened in physical coordinates. Four g-JODE fits improved in range coordinates, with median paired decrease 0.033 percentage points. The maximum fixed-origin physical refinement change across the 5/10-step scores and shifts was 0.000014 percentage points. The clean slow-row error share was 0.0043–0.0163%.

The [repeat-study step-200 results](results/fhn_repeats_200.csv) reproduce the reported fixed-origin physical medians (JODE 98.54 to 88.99%, sJODE 99.61 to 90.91%, g-JODE 91.41 to 65.95%). All five seeds per architecture improved. These coarse 32-subdivision results start near the zero-response error.

The [primary 60-minute row interventions](results/fhn_primary_5_200.csv) were also replayed with 32 subdivisions. The step-200 physical figures agree with the manuscript table to its displayed precision for the ordinary cases. For the divergent noisy g-JODE fast-row replacement, the coarse calculation gives 104,564.36%, which differs by about one percentage point from the printed refined value (104,563%); the manuscript reports numerical refinement sensitivity for that case.

This reproduction uses Python 3.11.9 with NumPy 2.4.6 and SciPy 1.17.1. The original supplement's separate environment and verification logs are in [the original analysis supplement](../../synthetic/README.md). The repeat fit comparison measures row sensitivity conditional on the fixed learned field; it does not establish a universal improvement from correcting the slow row.

The first-draft supplement's [dense FHN paths](../../synthetic/inputs/dense_paths.csv) and [directional diagnostics](../../synthetic/inputs/directions.csv) also support the final sections. The revision's author-supplied panels are [geometry](figures/fhn_geometry.pdf), [full-matrix horizon curves](figures/fhn_horizons.pdf), and [paired row changes](figures/fhn_paired_rows.pdf).

## Lorenz–96 reference path check

The [replay program](replay_lorenz_reference.py) computes the analytic state and variational equations with 16 and 32 RK4 subdivisions per observation interval. It retains the archived fitted transitions and compares them against the refined reference transition, using each benchmark's own error metric. From the repository root:

```sh
python reproducibility/final_revision/synthetic/replay_lorenz_reference.py --output replay/lorenz_reference.csv
```

The [recomputed output](results/lorenz_reference.csv) reproduces the reported step-200 reference discrepancies (0.664% for L96-U and 0.527% for L96-M). The leading model at steps 5, 10, 100 and 200 stays the same under both reference calculations in each benchmark. The final [Lorenz–96 horizon curves](figures/lorenz_horizons.pdf) are the supplied manuscript panel. The original [modal analyses and endpoint alignment data](../../synthetic/inputs/) remain the source of the other diagnostics.
