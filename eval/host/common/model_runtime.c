/* ============================================================
 * model_runtime.c - Model runtime of the host applications
 * ============================================================ */

#include <stdio.h>
#include <string.h>

#include "model_runtime.h"

bool model_runtime_init(model_runtime_t *mr, const viscum_model_t *model, const trace_t *tr, uint32_t seed)
{
    /* Buffer must hold the longest motif plus its end confirmation */
    double motif_samples = (double)model->motif_cfg.max_dur / trace_period(tr) + (double)(VISCUM_PEAK_CONFIRM + 1u);
    if (motif_samples > (double)RUNTIME_BUF_CAPACITY) {
        fprintf(stderr, "RUNTIME_BUF_CAPACITY (%u) below a whole motif (%.0f samples)\n", RUNTIME_BUF_CAPACITY, motif_samples);
        return false;
    }

    if (!viscum_runtime_init(&mr->rt, model, mr->motifs, RUNTIME_MOTIF_CAPACITY, mr->samples, RUNTIME_BUF_CAPACITY, seed)) {
        fprintf(stderr, "runtime init failed\n");
        return false;
    }
    return true;
}

bool model_runtime_feed(model_runtime_t *mr, const viscum_model_t *model, const trace_t *tr, uint32_t i, uint32_t seed, float *p)
{
    float t;
    if (!trace_observe(tr, i, &t, p)) {
        return false;
    }
    if (trace_block_first(tr, i) == i) {
        (void)model_runtime_init(mr, model, tr, seed);
    }
    viscum_runtime_update(&mr->rt, t, *p);
    return true;
}

bool model_runtime_predict(model_runtime_t *mr, const viscum_pred_ctx_t *ctx, const float *horizons, uint32_t n_horizons, const float *levels, uint32_t n_levels)
{
    mr->n_levels = n_levels;
    if (n_horizons > RUNTIME_MAX_HORIZONS || n_levels > RUNTIME_MAX_LEVELS || !viscum_runtime_predict(&mr->rt, ctx, horizons, n_horizons, levels, n_levels, mr->work, mr->V_q, mr->A_q, mr->n_reached)) {
        (void)memset(mr->n_reached, 0, sizeof(mr->n_reached));
        return false;
    }
    return true;
}

const float *model_runtime_V(const model_runtime_t *mr, uint32_t h)
{
    return (mr->n_reached[h] > 0u) ? &mr->V_q[h * mr->n_levels] : NULL;
}
