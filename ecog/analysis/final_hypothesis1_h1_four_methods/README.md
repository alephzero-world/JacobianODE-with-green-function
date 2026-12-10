# Hypothesis 1: four-method NREM/REM comparison

Methods: JODE, output-scaled sJODE, output-scaled Green rollout (sgJODE), and unscaled Green rollout (gJODE). All entries use the same four NREM and four REM intervals and seed 42.

| Method | NREM mean test raw MSE | REM mean test raw MSE |
|---|---:|---:|
| JODE | 173955.181 | 78776.439 |
| sJODE | 166438.887 | 117597.865 |
| sgJODE | 166207.603 | 117364.557 |
| gJODE | 169808.715 | 78571.619 |

Green responses use a 0.2-s horizon, 0.1-s start stride, unit channel perturbation, midpoint matrix exponential integration, and interval-median aggregation. Circos differences are NREM minus REM. With four intervals per state, results are descriptive and not a well-powered significance test.
