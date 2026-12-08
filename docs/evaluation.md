# Model evaluation

The evaluation measures how well Viscum predicts the harvested power, compared with reference predictors (the *baselines*), and what a prediction costs on a microcontroller. It lives in [`eval/`](../eval/):

| Step | Tool | Hardware | Output |
|---|---|---|---|
| Choose an energy environment | [`select_env.py`](../eval/host/select/select_env.py) | host | `build/prepare` configured |
| Train, evaluate, export to the device | `prepare` ([`eval/host/prepare/`](../eval/host/prepare/)) | host | `eval/out/<env>/prepare/`, `eval/target/data/` |
| Replay predictions on the device | firmware ([`eval/target/`](../eval/target/)), [`run.py`](../eval/host/deploy/run.py) | nRF52840 DK | `eval/out/<env>/deploy/report.txt` |
| Measure their energy | [`measure.py`](../eval/host/measure/measure.py) | Power Profiler Kit II | `eval/out/<env>/measure/` |
| Tune the settings | [`tune.py`](../eval/host/tune/tune.py) | host | `eval/out/<env>/tune/` |
| Robustness to the sampling | [`robust.py`](../eval/host/robust/robust.py) | host | `eval/out/<env>/robust/` |

Run every command from the project root. The [downstream tasks](downstream.md) reuse the model exported here.

## Requirements

- **Host**: CMake ≥ 3.13, a C11 compiler, Python 3, gnuplot for the plots.
- **Device**: an nRF52840 DK used as an evaluation platform, the nRF Connect SDK v3.4.1 with its toolchain, and a Power Profiler Kit II (PPK2) for the energy.

The scripts of the device find the SDK in `~/ncs` ([`ncs_env.sh`](../eval/host/deploy/ncs_env.sh)). Elsewhere, set `NCS_TOOLCHAIN` (toolchain folder) and `ZEPHYR_BASE`.

## Energy environments

An **energy environment** is a power trace and the model settings tuned for it:

- the trace `eval/data/<name>.csv`: two columns `t p`, time in seconds and power in watts, `#` comments allowed;
- the header [`eval/shared/env/env_<name>.h`](../eval/shared/env/): the tuned settings of the model (see [library.md](library.md#settings-of-a-model)).

The repository provides four environments, exported and preprocessed from the *Time-synchronized Energy Harvesting Traces* dataset.

| Environment | Harvester | Duration |
|---|---|---|
| `cars_0` | piezoelectric | 78 min |
| `jogging_0` | piezoelectric | 58 min |
| `office_1` | solar | 3 h |
| `stairs_0` | solar | 47 min |

To select an environment, run:

```sh
python3 eval/host/select/select_env.py
```

The script builds the library in `build/viscum`, and configures `build/prepare` for the environment.

## Accuracy: `prepare`

`prepare` runs four steps:
1. trains the model on the training part.
2. fits the baselines.
3. exports the model, the baselines and a replay of the test part to `eval/target/data/`.
4. evaluates every method on the test part.

To evaluate the selected energy environment:

```sh
cmake --build build/prepare && ./build/prepare/main
```

The trace is cut into 60 s blocks, 8 of every 10 for training and 2 for test. On each test block, every method predicts every 0.5 s at horizons of 0.1 to 5 s, and the model's scores are a mean ± std over 10 sampling seeds.

### Methods

| Method | Prediction |
|---|---|
| `model` | Viscum: quantiles of the sampled paths |
| `persistence` | Last value, spread by the quantiles of its training errors |
| `ar` | AR(p), order chosen by BIC, spread by the quantiles of its training errors |
| `ewma` | Exponentially weighted moving average, time constant fitted on a grid, spread by its training errors |
| `mlp` | Multilayer perceptron (two hidden layers of 32 units) predicting the quantiles directly |

The training errors that spread the point forecasts come from the last 20 % of the training part, which the fit does not see. The baselines run on the device too ([`eval/shared/baselines.h`](../eval/shared/baselines.h)).

### Metrics

At every horizon, the predicted quantiles are compared with the true value:

| Metric | Definition | Better |
|---|---|---|
| `cover` | Share of the true values outside the 95 % interval (5 % for a calibrated method) | close to 5 % |
| `sharp` | Width of the 95 % interval | lower |
| `PL` | Mean pinball loss over the 17 quantile levels | lower |
| `PL skill` | Gain of the PL over persistence: 100 × (1 − PL / PL of persistence) | higher |
| `VS` | Variogram score: error on the gaps between pairs of horizons, from joint draws of each method; rates the shape of the predicted trajectory | lower |
| `VS skill` | Gain of the VS over persistence | higher |

### Ablations

`--ablation=NAME` removes one mechanism of the model:

| Name | Effect |
|---|---|
| `fixed-windows` | Cut the motifs at a fixed period (the mean motif duration) instead of at peaks |
| `no-ngram` | Predict the next regime from the label frequencies only |
| `no-prefix` | Ignore the motif in progress: draw the current exemplar from its prior |
| `no-reversion` | Chain the relative shapes without converging to the regime means |

An ablation run writes the outputs to `eval/out/<env>/prepare-NAME/` and writes no device export.

### Sampling and perturbations

Trace options of `prepare` change how the sensor delivers the test part. Every method is still trained and fitted on the training part as recorded, and the ground truth stays the recorded trace:

| Option | Effect |
|---|---|
| `--sample-rate=F` | The sensor reads one test sample in 1 / F, a whole number (F from 0.02 to 1). The others are not delivered |
| `--jitter=X` | Independent sampling intervals of the test part, of relative standard deviation X (uniform, 0 to 0.5) |
| `--outage-share=L` | Share of the test samples read lost in sensor outages (0 to 0.9. Default 0, none) |
| `--outage-duration=D` | Mean outage (s), needed by `--outage-share` |

With `--sample-rate`, the sensor delivers a measurement only every 1 / F ticks, from the start of each block. The baselines repeat the last value at the other ticks.

With `--jitter`, the test part is read again at the new instants, by linear interpolation of the recorded samples (seed `JITTER_SEED`), and the predictions are scored against the recorded trace at 100 Hz.

The outages follow a two-state Markov chain (seed `OUTAGE_SEED`), restarted working at each block, drawn after the resampling, on the samples read only. The predictors receive `NAN`: the model skips the sample, the baselines repeat the last value. The ground truth stays the true value, and a prediction is scored only at an instant whose measurement is delivered.

## Robustness: `robust.py`

[`robust.py`](../eval/host/robust/robust.py) changes one setting of the test part at a time, and runs `prepare --robust` at every point.

```sh
python3 eval/host/robust/robust.py                            # selected environment, every sweep
```

| Sweep | Values | Nominal |
|---|---|---|
| `sample-rate` | sampling rate of the sensor on the test part: 2, 4, 10, 20, 50, 100 Hz | 100 Hz |
| `jitter` | relative std of the sampling intervals, 0 to 50 % | 0 |
| `outage-share` | share of the samples lost, 0 to 50 %, outages of 0.5 s | 0 |

Results, in `eval/out/<env>/robust/`:
- `results.csv`: per sweep, value and method, the share of the samples read that are lost and the scores of the evaluation table (`pl`, `skill`, `vs`, `vs_skill`, `cover`, `sharp`) with their standard deviations over the runs;
- `report.txt`: the PL and VS skills per sweep.

### Outputs

| File | Content |
|---|---|
| `eval/out/<env>/prepare/report.txt` | The console: per method, the on-device memory and the host time per prediction, then the metrics over the whole grid |
| `eval/out/<env>/prepare/eval/metrics.csv` | `cover`, `sharp`, `pl`, `skill` per horizon and method, with their standard deviations |
| `eval/out/<env>/prepare/eval/vs.csv` | VS and VS skill per method |
| `eval/out/<env>/prepare/training/` | Training trace, motifs and regimes, for the plots |
| `eval/out/<env>/prepare/snapshots/` | Full predictions of every method at a few test instants: regularly, and where the model scores worst |
| `eval/target/data/` | Sources of the device: model, baselines, replayed trace, task decisions (see [library.md](library.md#deploy-a-trained-model)) |

The `.csv` files of `prepare` are whitespace-separated, with a `#` header line.

### Plots

```sh
gnuplot -p eval/host/prepare/plots/plot_regimes.gp eval/host/prepare/plots/plot_reconstruction.gp \
           eval/host/prepare/plots/plot_snapshots.gp eval/host/prepare/plots/plot_skill.gp
```

The plots go to `eval/out/<env>/prepare/plots/`:

| Plot | Content |
|---|---|
| `regimes.png` | One panel per regime: its training motifs |
| `reconstruction.png` | End of the training trace and its motifs |
| `snapshots/snap_NNN.png` | One per snapshot: the prediction of every method |
| `skill.png` | PL skill per horizon and method; PL and VS skills over the whole grid |

The scripts plot the last selected environment.

## Cost on the device

The firmware replays the first 30 s of the test part through the exported model and baselines.
- **Predictions**: every second (`REPLAY_PERIOD`, [`config_target.h`](../eval/target/config_target.h)), every method predicts at six horizons (0.1 to 5 s).
- **Measurements**: scores the predictions and measures the time, RAM and stack of two kinds of prediction:
  - `multi`: every horizon and 17 levels at once.
  - `unit`: one horizon and one level.
- **Task decisions**: it also replays the decisions of the [downstream tasks](downstream.md).
- **Runs**: the replay runs 10 times, as on the host.

### Build, flash and record the console

After `prepare`:

```sh
eval/host/deploy/ncs_env.sh west build -p auto -b nrf52840dk/nrf52840 eval/target -d build/target
eval/host/deploy/ncs_python.sh eval/host/deploy/run.py [port]
```

`run.py` flashes the board, prints its console (J-Link VCOM, 115200 baud) and saves it to `eval/out/<env>/deploy/report.txt`. Without a port, it takes the first J-Link console.

The console gives:
- the scores of the replayed predictions per horizon and method;
- for each method, the time (mean and maximum) and the RAM: state, buffers, stack peak;
- the same costs for the task decisions of the model.

### Energy

Every timed prediction is marked on GPIO:
- a *window* pin is high during the call;
- five *code* pins identify the method and the kind of prediction;
- a long window marks the start of each run.

Wire them to the digital inputs of the PPK2:

| PPK2 input | DK pin | Signal |
|---|---|---|
| D0 | P1.03 | Window |
| D1 to D3 | P1.04 to P1.06 | Method (0: model, then the baselines) |
| D4, D5 | P1.07, P1.08 | Kind: multi, unit, checkpointing or transmission decision |

1. Record the current of the DK with the PPK2 during a run of `run.py`, its digital inputs enabled.
2. Export the capture as CSV into `eval/out/<env>/deploy/`.
3. Run:

```sh
python3 eval/host/measure/measure.py                               # list the captures and ask
```

The energy of a call is the supply voltage × the mean current while its window is high × its mean time on the console. The supply voltage is read by the device unless `vdd_V` is given. The *net* energy subtracts the rest current, measured over the last 200 ms of the capture. The `covered` column checks the wiring: the share of the marked time the PPK2 saw, near 100 %.

`measure.py` writes:
- `eval/out/<env>/measure/report.txt`: the energy per method and kind of prediction, and per task decision;
- `eval/out/<env>/measure/tasks_energy.csv`: the net energy of a task decision, read by [`downstream`](downstream.md).

## Tuning

[`tune.py`](../eval/host/tune/tune.py) searches the model settings of the selected environment on a grid.
- **Scoring**: it scores each configuration with `prepare --tune`, which trains on the training blocks and evaluates the model alone on the validation blocks. The test blocks stay unseen.
- **Objectives**: the mean PL over the horizons, and the host time per prediction.
- **Choice**: it ranks the Pareto front of the two objectives and asks which configuration to write into the header of the environment.

```sh
python3 eval/host/tune/tune.py --configs 1000 --seed 1     # 1000 configurations drawn at random
```

The scripts builds its own copy of the library and of `prepare` in `build/tune/` and runs configurations in parallel, one per performance core. The default grid is `GRID` in `tune.py`.

The results go to `eval/out/<env>/tune/`:
- `results.csv`: every configuration, its PL, its cost and its rank on the front;
- `report.txt`;
- `pareto.png`.

After writing a configuration, run `prepare` again to export it.
