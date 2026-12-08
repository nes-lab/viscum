# Viscum library

Viscum predicts the distribution of the future harvested power, and of the energy accumulated up to a horizon, on a microcontroller. The library lives in [`viscum/`](../viscum/). Training runs offline, and predictions run on the target device.

This page shows how to build the library, train a model, run it on a device and size its memory. For a complete runnable example, start with the [demo](demo.md).

## Contents

| File | Role | Device |
|---|---|---|
| [`viscum_runtime.h`](../viscum/viscum_runtime.h) | Entry point on the device: the model type, streaming updates, prediction | yes |
| [`viscum_motif.h`](../viscum/viscum_motif.h) | Streaming detection of the motifs (segments of the power trace) | yes |
| [`viscum_regime.h`](../viscum/viscum_regime.h) | Regimes (clusters of motifs) and their exemplars | yes |
| [`viscum_ngram.h`](../viscum/viscum_ngram.h) | N-gram tables of the regime sequence | yes |
| [`viscum_prediction.h`](../viscum/viscum_prediction.h) | Path sampling and quantiles | yes |
| [`viscum_training.h`](../viscum/viscum_training.h) | Training: regimes, n-grams, residual | no |
| [`viscum_export.h`](../viscum/viscum_export.h) | Export of a trained model as C source | no |
| [`viscum_config.h`](../viscum/viscum_config.h) | Compile-time settings and constants | yes |

## How a prediction works

A model is learnt from a training trace in three steps:

1. **Motifs.** A causal detector cuts the trace into motifs: a motif ends at a confirmed peak above a threshold, or after a maximal duration without a peak. Each motif is stored as a duration and a shape of `VISCUM_MOTIF_POINTS` points.
2. **Regimes.** K-means groups the motifs by duration and relative shape (the shape minus its start value). Each regime keeps a few member motifs, the *exemplars*, quantised on 8 bits, and the mean value of its members.
3. **N-grams.** The sequence of regime labels gives n-gram counts: which regime follows a history of regimes.

At run time, a prediction:

1. matches the motif in progress (its *prefix*) against the exemplars, which gives a posterior over the exemplar being followed.
2. predicts the next regimes from the last labels with the n-grams, backing off to shorter histories when a history was rarely observed.
3. samples motif paths up to the horizons by Monte Carlo: the current exemplar, then exemplars of the predicted regimes, chained from the last measured value and converging to the mean value of each regime.
4. summarises the paths by specific quantiles.

The prediction returns two quantities at every horizon *h*:
- the **value** *V*: the power at *h*;
- the **accumulated value** *A*: the integral of the power from now to *h*, i.e. the harvested energy.

## Build

### On a host: static libraries

```sh
cmake -S viscum -B build/viscum && cmake --build build/viscum
```

The build produces two static libraries and exports them to `build/viscum/viscumTargets.cmake`:

| Target | Content |
|---|---|
| `viscum::viscum` | Device code: detection, regimes, n-grams, prediction, runtime |
| `viscum::viscum_training` | Training and export, linked with `viscum::viscum` |

Import them in another CMake project, as the [demo](../demo/CMakeLists.txt) does:

```cmake
include(${VISCUM_BUILD_DIR}/viscumTargets.cmake)
target_link_libraries(my_app PRIVATE viscum::viscum_training)
```

### In a firmware: compile the sources

A firmware compiles the device sources directly. [`viscum.cmake`](../viscum/viscum.cmake) lists them in `VISCUM_SOURCES`. With Zephyr, as in [`eval/target/CMakeLists.txt`](../eval/target/CMakeLists.txt):

```cmake
include(path/to/viscum/viscum.cmake)
target_sources(app PRIVATE ${VISCUM_SOURCES})
target_include_directories(app PRIVATE path/to/viscum)
target_compile_definitions(app PRIVATE VISCUM_MAX_EXEMPLARS=96u VISCUM_PRED_MAX_SAMPLES=16u)  # sizes of the model, see below
```

The device needs single-precision floating point. Add `-ffp-contract=off` if the device must reproduce the host predictions bit for bit.

## Train a model

Training runs on a host with `viscum::viscum_training`. Each step below names the function to call, then the work buffers it needs.

1. **Set the predictor and the detector.** Call `viscum_pred_init` with the prediction settings (table below) and the storage of the n-gram table. Set `model.motif_cfg` (`peak_thr`, `max_dur`, `refractory`) and the training value range `model.pred.p_min`, `model.pred.p_max`.
2. **Detect the motifs.** Call `viscum_motif_init` on a buffer large enough for every training motif, then `viscum_motif_update` for each training sample.
3. **Learn the residual** (optional, recommended). For each sample of each motif, compute the sample value minus `viscum_motif_value(motif, t - t_start)`, and feed them to `viscum_train_residuals`. The prediction adds one draw of residuals to each path, which spreads the paths around the motif shapes.
4. **Fit the regimes.** `viscum_train_regimes` clusters the motifs and returns a label per motif. With `medoids = true`, the process obtain better exemplars.
5. **Learn the n-grams.** Call `viscum_train_ngrams` on the label sequence. Insert a label `0` wherever the trace has a gap.
6. **Compact the n-gram table** (optional). `viscum_train_compact_ngrams` stores the n-grams with 16-bit keys and 8-bit counts. Otherwise the model keeps the raw hash table.

The [demo](demo.md) runs steps 1, 2, 4 and 5 on a synthetic signal. The evaluation runs all six in [`eval/host/prepare/train.c`](../eval/host/prepare/train.c) (`train_steps`), which also sets the peak threshold to a quantile of the training values.

### Settings of a model

| Setting | Field | Meaning | Tuned values (evaluation) |
|---|---|---|---|
| Peak threshold | `motif_cfg.peak_thr` | Minimum value of a peak | 0.90 to 0.95 quantile of the training values |
| Maximum duration | `motif_cfg.max_dur` | A motif without a peak is cut after it (s) | 1.0 to 1.6 s |
| Refractory period | `motif_cfg.refractory` | Minimum time between two peaks (s) | 0.3 s |
| Regimes | `n_regimes` of `viscum_train_regimes` | Number of clusters, at most `VISCUM_MAX_REGIMES` | 6 to 15 |
| Exemplars | `n_exemplars` of `viscum_train_regimes` | Exemplars per regime; `VISCUM_MAX_EXEMPLARS` in all | 4 to 8 |
| Duration weight | `w_dur` of `viscum_train_regimes` | Weight of the duration against the shape in the clustering | 1 |
| History order | `pred.cfg.hist_order` | Length of the n-gram histories, at most `VISCUM_NGRAM_MAX_ORDER` | 2 to 4 |
| Minimum observations | `pred.cfg.ngram_min_obs` | The back-off skips histories observed fewer times | 10 to 20 |
| Prefix scale | `pred.cfg.sigma` | Scale of the likelihood of the motif in progress (value units) | 10 to 20 µW |
| Convergence time | `pred.cfg.offset_tau` | Time constant of the convergence of the paths to the mean value of their regime (s). 0: none | 0 to 2 s |
| Paths | `pred.cfg.n_samples` | Paths per prediction, at most `VISCUM_PRED_MAX_SAMPLES`. best a power of 2 | 16 |

The evaluation tuned these values per energy environment (see [evaluation.md](evaluation.md)).

## Predict on the device

### Storage

| Buffer | Size | Example (evaluation) |
|---|---|---|
| Model (`viscum_model_t`) and its n-gram table | read-only, can stay in flash: `viscum_model_memory` | about 6 kB |
| Closed motifs | `viscum_motif_t[n_motifs]`, `n_motifs` ≥ `hist_order` | 8 |
| Motif in progress | `viscum_sample_t[n_samples]`, `n_samples` ≥ `max_dur` / sampling period + 3 | 192 |
| Work buffer of a prediction | `VISCUM_PRED_WORK_FLOATS(n_samples, n_horizons)` floats | |
| Outputs | `V_q`, `A_q`: `n_horizons * n_levels` floats each; `n_reached`: `n_horizons` | |
| Stack, during a prediction | at most `VISCUM_PRED_SCRATCH_BYTES(n_samples, n_exemplars)` | |

`viscum_runtime_memory` returns the RAM of the runtime state and of its motif buffers.

## Deploy a trained model

The model is a plain structure (`viscum_model_t`) that points to its n-gram table. It is deployed as C source: `const` initialisers compiled into the firmware, which stay in flash.

[`viscum_export.h`](../viscum/viscum_export.h) writes this source on the host, after training:
- `viscum_export_model_c` writes a `.c` file that defines the model and its n-gram table, with floats as exact hexadecimal literals;
- `viscum_export_definitions` writes the compile definitions that the firmware must use.

```c
#include "viscum_export.h"

/* After training: model.c defines const viscum_model_t my_model */
FILE *f = fopen("model.c", "w");
viscum_export_model_c(f, &model, "my_model", "my_model.h");  /* NULL: include viscum_runtime.h only */
fclose(f);

/* Compile definitions: -DVISCUM_MAX_EXEMPLARS=96u -DVISCUM_PRED_MAX_SAMPLES=16u */
viscum_export_definitions(stdout, &model, "-D", " ");
```

On the device, compile `model.c` with the device sources ([firmware build](#in-a-firmware-compile-the-sources)) and these definitions. `my_model.h` only needs to declare `extern const viscum_model_t my_model`. Then pass `&my_model` to `viscum_runtime_init`. The firmware does not need `viscum_training.c` or `viscum_export.c`.

## Configuration

[`viscum_config.h`](../viscum/viscum_config.h) has two parts:
- **Settings**: each one can be overridden at build time with `-DNAME=value`.
- **Fixed constants**: imposed by the code (encodings, tables, algorithms).

| Setting | Default | Meaning |
|---|---|---|
| `VISCUM_MOTIF_POINTS` | 16 | Shape points of a motif |
| `VISCUM_MAX_REGIMES` | 16 | Maximum regimes (at most 255: 8-bit labels) |
| `VISCUM_MAX_EXEMPLARS` | 384 | Exemplars of all the regimes; set it to the model value on the device |
| `VISCUM_NGRAM_MAX_ORDER` | 8 | Maximum history length |
| `VISCUM_KMEANS_ITERS`, `VISCUM_KMEDOIDS_ITERS` | 50, 20 | Iterations of the offline clustering |
| `VISCUM_NGRAM_MAX_LOAD` | 0.7 | Maximum fill of the n-gram hash table |
| `VISCUM_PRED_MAX_DEPTH` | 512 | Maximum motifs in a path |
| `VISCUM_PRED_MAX_SAMPLES` | 256 | Maximum paths per prediction; sizes the work buffers |
| `VISCUM_PREFIX_POINTS` | 10 | Points of the motif in progress matched against the exemplars |
| `VISCUM_POSTERIOR_CUTOFF` | 32 | Exemplars less likely than e^-32 times the best one get no weight |
| `VISCUM_RESID_POINTS` | 17 | Quantiles kept for the observation residual |
| `VISCUM_QUANTILE_SORT_MAX_POINTS`, `VISCUM_QUANTILE_SORT_POINTS_PER_LEVEL` | 128, 4 | When to sort all the points rather than select the quantiles |
