# Demo

The demo in [`demo/`](../demo/) implements a small complete use of Viscum: it trains a model on a synthetic power signal, then predicts the power at a few horizons while new points arrive. It needs no energy trace, no device and no other part of the repository.

## Build and run

From the project root:

```sh
cmake -S viscum -B build/viscum && cmake --build build/viscum
cmake -S demo -B build/demo && cmake --build build/demo
./build/demo/main
```

In VS Code, the task `demo-build` builds both, and the launch configuration `demo` runs the demo under the debugger. Every 0.7 s, it prints the 10 %, 50 % and 90 % quantiles of the power predicted at 0.25, 0.5 and 1 s, next to the actual power at that time.

## What the code does

[`main.c`](../demo/main.c) has two phases. [`config_demo.h`](../demo/config_demo.h) holds every setting.

**Power source.** [`read_power`](../demo/main.c#L19) returns a sinusoid of mean 50 and amplitude 40, period 1 s, sampled every 10 ms. Replace it with the readings of your sensor.

**1. Training** (the first 60 s, [`main.c:38`](../demo/main.c#L38)):

1. Set the motif detection and the prediction settings, then initialise the predictor and a motif detector (`viscum_pred_init`, `viscum_motif_init`).
2. Feed each training point to the detector (`viscum_motif_update`), which cuts the signal into motifs.
3. Cluster the motifs into regimes (`viscum_train_regimes`), then count the n-grams of their labels (`viscum_train_ngrams`).

**2. Prediction** (the next 10 s, [`main.c:73`](../demo/main.c#L73)):

1. Start the runtime on the trained model (`viscum_runtime_init`).
2. Feed each new point to the runtime (`viscum_runtime_update`).
3. Every 0.7 s, build the prediction context and predict the quantiles at every horizon (`viscum_runtime_build_ctx`, `viscum_runtime_predict`).

The demo trains and predicts in the same program. To run the prediction on a device without training there, export the model after phase 1 and compile it into the firmware (see [Deploy a trained model](library.md#deploy-a-trained-model)).

## Settings

| Group | Settings of `config_demo.h` |
|---|---|
| Power source | `POWER_MEAN`, `POWER_AMPLITUDE`, `POWER_PERIOD`, `SAMPLE_PERIOD` |
| Timeline | `TRAIN_DURATION` (60 s), `RUN_DURATION` (10 s), `PREDICT_PERIOD` (0.7 s) |
| Model | `PEAK_THRESHOLD`, `MOTIF_MAX_DUR`, `PEAK_REFRACTORY`, `N_REGIMES`, `N_EXEMPLARS`, `DURATION_WEIGHT`, `HIST_ORDER`, `NGRAM_MIN_OBS`, `PREFIX_SIGMA`, `OFFSET_TAU`, `N_SAMPLES`, `RNG_SEED` |
| Storage | `TRAIN_MOTIFS`, `NGRAM_CAPACITY`, `NGRAM_WORK_CAPACITY`, `RUNTIME_MOTIFS`, `MOTIF_SAMPLES` |
| Prediction | `HORIZON_VALUES` (s), `LEVEL_VALUES` (quantile levels) |

[library.md](library.md#settings-of-a-model) explains the model settings.