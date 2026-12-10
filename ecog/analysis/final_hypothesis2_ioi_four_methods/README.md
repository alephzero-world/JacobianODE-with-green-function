# IOI multi-method figure suite

All comparisons use seed 42 and the same group-preserving split. The held-out test source contains three independent 2-second intervals (12 nested half-second windows).

## Overall comparison

| Method | Val raw MSE | Test raw MSE | Test scaled MSE | Zero-J improvement | Training time |
|---|---:|---:|---:|---:|---:|
| JODE | 148950.532 | 146718.551 | 0.020494 | 56.83% | 78.7 s |
| sJODE | 144904.246 | 168068.306 | 0.023986 | 50.55% | 280.5 s |
| sgJODE | 145287.245 | 167785.607 | 0.023948 | 50.63% | 362.7 s |
| gJODE | 144216.497 | 139229.119 | 0.019359 | 59.03% | 98.3 s |

## Interpretation

- gJODE has the lowest held-out test MSE in this single split.
- These rankings are descriptive: only one split, one seed, and three independent held-out intervals are available.
- The twelve half-second windows are nested within those three intervals and are not independent replicates.

## Files

Figures 01-08 provide learning, prediction, Jacobian, Green-response, and pairwise structural comparisons. CSV files contain the exact values used in the report.
