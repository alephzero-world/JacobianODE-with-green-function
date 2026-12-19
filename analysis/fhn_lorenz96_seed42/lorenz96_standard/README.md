# Standard Lorenz-96 (12D)

All five GPU runs use seed 42, a 512×512 hidden network, and the same clean split of 26 training, six validation, and eight test trajectories. Each run had a 60-minute budget. The observation interval is 0.0179521799 model time units. The forecast uses 15 observed samples and predicts the next 10. [Data manifest](data/manifest.json) · [Benchmark data](data/lorenz96.npz)

## Saved runs

| Model | Configuration | Training record | Training source |
| --- | --- | --- | --- |
| [JODE](JODE/) | [Config](JODE/config.json) | [Log](JODE/training.log) | [Launcher provenance, job 1](source/README.md#jode-sjode-and-gjode) |
| [sJODE](sJODE/) | [Config](sJODE/config.json) | [Log](sJODE/training.log) | [Launcher provenance, job 2](source/README.md#jode-sjode-and-gjode) |
| [gJODE](gJODE/) | [Config](gJODE/config.json) | [Log](gJODE/training.log) | [Launcher provenance, job 3](source/README.md#jode-sjode-and-gjode) |
| [TS-JODE](TS-JODE/) | [Config](TS-JODE/config.json) | [History](TS-JODE/history.csv) | [Launcher provenance, job 2](source/README.md#ts-jode) |
| [SPIN Stage 1](SPIN-Stage1/) | [Config](SPIN-Stage1/config.json) | [History](SPIN-Stage1/history.csv) | [Training arm provenance](source/README.md#spin-stage-1) |

Each model folder contains saved metrics and test predictions. TS-JODE also includes its selected weights and fitted time scales. JODE, sJODE and gJODE retain checkpoint indices, but the selected weights indexed there were unavailable. The SPIN Stage 1 archive has no selected weights.

The JODE family uses RK4 (3/8 rule) with clipped AdamW and a physical-coordinate forecast and loop loss. SPIN Stage 1 uses adaptive Kvaerno3 and fixed-rate Adam. The run configs give the model-specific validation criteria and numerical settings. TS-JODE applied inverse final-layer initialization; archived sJODE did not.

## Additional 5% noise run

The [5% JODE run](JODE-5pct/) includes the selected checkpoint, predictions, training code, package versions and a Green-error comparison against the clean JODE fit.

## Replaying the paper results

Run the following command from this directory with NumPy, SciPy and Matplotlib installed. It checks saved predictions and the 200 Green horizons. GPU training is separate. [Paper results and figures](results/README.md) · [Training-source provenance](source/README.md)

```sh
python ../verify.py lorenz96_standard --green
```

The comparison previously called “clean-paper” used this same dataset and a separate seven-horizon Green metric. The paper results here use pooled physical-coordinate Frobenius error over the 24 shared test starts.
