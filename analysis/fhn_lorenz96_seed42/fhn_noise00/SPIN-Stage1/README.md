# SPIN-ODE Stage 1 on FHN with 0% observation noise

The prior fixed-learning-rate GPU run selected its checkpoint at 58.37 minutes and reached the validation plateau at 66.02 minutes.

- [Run configuration](config.json), [learning history](history.csv), and [test metrics](metrics.json)
- [Best checkpoint](best_params.npz) and [saved test predictions](predictions.npz)
- [Dataset and split manifest](../data/manifest.json)
- [Original run archive](https://github.com/leDecadent/Applied-mathematics/tree/46e336f89d70397d3c9147cdbdb22b16fab77ae1/analysis/fhn_seed42_four_models/runs/noise00/SPIN)

From this model folder, print the archived settings with the run launcher.

```sh
python run.py --plan
```

See the [GPU setup and training commands](../../shared/fhn/README.md) to check the training path or start a new run.
