# Time-Scaled JacobianODE on FHN with 5% observation noise

The matched portable sJODE runner supplied the reflected-DFT training times and inverse initialization of the final affine layer.

- [Run configuration](config.json), [learning history](history.csv), and [test metrics](metrics.json)
- [Best checkpoint](best_params.npz) and [saved test predictions](predictions.npz)
- [Dataset and split manifest](../data/manifest.json)
- [Original run archive](https://github.com/leDecadent/Applied-mathematics/tree/46e336f89d70397d3c9147cdbdb22b16fab77ae1/analysis/fhn_lorenz96_seed42/fhn05_ts_jode/runs/TS-JODE)

From this model folder, print the archived settings with the run launcher.

```sh
python run.py --plan
```

See the [GPU setup and training commands](../../shared/fhn/README.md) to check the training path or start a new run.
