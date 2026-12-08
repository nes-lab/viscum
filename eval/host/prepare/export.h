/* ============================================================
 * export.h - Export folder, training figures, device export
 *
 * Exports go to eval/out/<env>/prepare[-<ablation>]/: training figures in training/.
 * Target C sources in DEVICE_DIR (any other file there is removed): viscum_data.c, viscum_model_flags.cmake, replay_data.c, baselines_data.c, nn_data.c, tasks_data.c.
 * ============================================================ */

#ifndef EXPORT_H
#define EXPORT_H

#include <stdio.h>
#include <stdint.h>
#include <stdbool.h>

#include "trace.h"
#include "train.h"
#include "baselines.h"
#include "pretasks.h"
#include "viscum_runtime.h"

/* Set and create the export folder and subfolders (and DEVICE_DIR without ablation).
 * False if a folder cannot be created. */
bool  export_open_dir(train_ablation_t ablation);

/* Full path of rel (< SNAP_PATH_LEN) in the export folder; valid until the next call. */
const char *export_path(const char *rel);

/* Write one motif as a polyline from t_start, label in column 3, then a blank line. */
void  export_motif(FILE *f, double t_start, const viscum_motif_t *m, unsigned label);

/* Write the training figures in TRAINING_DIR. */
bool  export_training(const trace_t *tr, uint32_t n_train, const viscum_model_t *model, const train_result_t *res);

/* Write the target C sources in DEVICE_DIR; replay_base is fitted at REPLAY_HORIZON_VALUES. */
bool  export_device(const trace_t *tr, uint32_t n_train, const viscum_model_t *model, const baselines_t *replay_base, const pretasks_t *pretasks);

#endif /* EXPORT_H */
