/* ============================================================
 * model_runtime.h - On-device runtime (viscum_runtime.h) with buffers sized for every host use (evaluation, snapshots, tasks).
 * ============================================================ */

#ifndef MODEL_RUNTIME_H
#define MODEL_RUNTIME_H

#include <stdint.h>
#include <stdbool.h>

#include "config_host.h"
#include "trace.h"
#include "tasks.h"
#include "viscum_runtime.h"

/* Runtime plus the quantiles of its last prediction:
 * V_q/A_q[h * n_levels + l]; n_reached[h] paths reach horizon h (0: none). */
typedef struct {
    viscum_runtime_t  rt;
    viscum_motif_t    motifs[RUNTIME_MOTIF_CAPACITY];
    viscum_sample_t   samples[RUNTIME_BUF_CAPACITY];
    uint32_t          n_levels;
    float             V_q[RUNTIME_MAX_HORIZONS * RUNTIME_MAX_LEVELS];
    float             A_q[RUNTIME_MAX_HORIZONS * RUNTIME_MAX_LEVELS];
    uint32_t          n_reached[RUNTIME_MAX_HORIZONS];
    float             work[VISCUM_PRED_WORK_FLOATS(VISCUM_PRED_MAX_SAMPLES, RUNTIME_MAX_HORIZONS)];
} model_runtime_t;

/* Start the runtime with sampling seed `seed`.
 * False on failure or if the buffer cannot hold a whole motif (it would cut motifs short). */
bool model_runtime_init(model_runtime_t *mr, const viscum_model_t *model, const trace_t *tr, uint32_t seed);

/* Feed trace sample i as delivered (*p: NAN if dropped), restarting the runtime cold at each block start.
 * False if i cannot be read. */
bool model_runtime_feed(model_runtime_t *mr, const viscum_model_t *model, const trace_t *tr, uint32_t i, uint32_t seed, float *p);

/* Predict quantiles at horizons[n_horizons] and levels[n_levels] (both non-decreasing, within the RUNTIME_MAX_* bounds).
 * False on failure. */
bool model_runtime_predict(model_runtime_t *mr, const viscum_pred_ctx_t *ctx, const float *horizons, uint32_t n_horizons, const float *levels, uint32_t n_levels);

/* n_levels quantiles of horizon h of the last prediction, NULL if none. */
const float *model_runtime_V(const model_runtime_t *mr, uint32_t h);

/* Task predictor (tasks.h) backed by this runtime. */
static inline task_model_t model_runtime_task_model(model_runtime_t *mr)
{
    return (task_model_t){ .rt = &mr->rt, .paths = mr->work };
}

#endif /* MODEL_RUNTIME_H */
