/* ============================================================
 * viscum_runtime.c - On-device prediction
 * ============================================================ */

#include <stddef.h>
#include <math.h>

#include "viscum_runtime.h"

bool viscum_runtime_init(viscum_runtime_t *rt, const viscum_model_t *model, viscum_motif_t *motifs, uint32_t n_motifs, viscum_sample_t *samples, uint32_t n_samples, uint32_t seed)
{
    if (rt == NULL || model == NULL || n_motifs < model->pred.cfg.hist_order) {
        return false;
    }
    rt->model = model;
    rt->seed  = seed;
    return viscum_motif_init(&rt->det, &model->motif_cfg, motifs, n_motifs, samples, n_samples);
}

void viscum_runtime_update(viscum_runtime_t *rt, float t, float p)
{
    if (isnan(p)) {
        return;     /* measurement lost */
    }
    (void)viscum_motif_update(&rt->det, t, p, NULL);
}

uint32_t viscum_runtime_extract_motifs(const viscum_runtime_t *rt, viscum_motif_t *motifs, uint8_t *labels, uint32_t max_out)
{
    uint32_t n = viscum_motif_count(&rt->det);
    uint32_t first = (n > max_out) ? n - max_out : 0u;
    for (uint32_t i = first; i < n; i++) {
        const viscum_motif_t *m = viscum_motif_at(&rt->det, i);
        motifs[i - first] = *m;
        labels[i - first] = viscum_regime_predict(&rt->model->regimes, m);
    }
    return n - first;
}

bool viscum_runtime_build_ctx(const viscum_runtime_t *rt, viscum_pred_ctx_t *ctx)
{
    const viscum_sample_t *s;
    uint32_t n_s = viscum_motif_progress(&rt->det, &s);
    if (n_s == 0u) {
        return false;
    }

    /* --- Label the last closed motifs (at most hist_order, oldest first) --- */
    uint32_t n = viscum_motif_count(&rt->det);
    uint32_t order = rt->model->pred.cfg.hist_order;
    uint32_t first = (n > order) ? n - order : 0u;
    ctx->hist_len = 0u;
    for (uint32_t i = first; i < n; i++) {
        ctx->hist[ctx->hist_len++] = viscum_regime_predict(&rt->model->regimes, viscum_motif_at(&rt->det, i));
    }

    /* --- Resample the motif in progress --- */
    ctx->elapsed     = s[n_s - 1u].t - s[0].t;
    ctx->elapsed_min = (n_s > VISCUM_PEAK_CONFIRM) ? s[n_s - 1u - VISCUM_PEAK_CONFIRM].t - s[0].t : 0.0f;  /* it may have ended there (unconfirmed peak) */
    ctx->p_now       = s[n_s - 1u].p;
    ctx->n_prefix    = (uint8_t)((n_s < VISCUM_PREFIX_POINTS) ? n_s : VISCUM_PREFIX_POINTS);
    viscum_motif_resample(s, n_s, ctx->prefix, ctx->n_prefix);
    return true;
}

/* Seed of one prediction, from the runtime seed and the context. */
static uint32_t prediction_seed(uint32_t seed, const viscum_pred_ctx_t *ctx)
{
    uint32_t h = viscum_hash(VISCUM_HASH_INIT, &seed, sizeof(seed));
    h = viscum_hash(h, ctx->hist, ctx->hist_len);
    h = viscum_hash(h, &ctx->elapsed, sizeof(ctx->elapsed));
    h = viscum_hash(h, ctx->prefix, ctx->n_prefix * (uint32_t)sizeof(ctx->prefix[0]));
    return viscum_hash(h, &ctx->p_now, sizeof(ctx->p_now));
}

bool viscum_runtime_paths(const viscum_runtime_t *rt, const viscum_pred_ctx_t *ctx, const float *horizons, uint32_t n_horizons, uint32_t n_paths, float *decay, float *V_paths, float *A_paths)
{
    const viscum_model_t *m = rt->model;
    return viscum_pred_paths(&m->pred, &m->regimes, ctx, horizons, n_horizons, prediction_seed(rt->seed, ctx), n_paths, decay, V_paths, A_paths);
}

bool viscum_runtime_predict(const viscum_runtime_t *rt, const viscum_pred_ctx_t *ctx, const float *horizons, uint32_t n_horizons, const float *levels, uint32_t n_levels, float *work, float *V_q, float *A_q, uint32_t *n_reached)
{
    const viscum_model_t *m = rt->model;
    return viscum_pred_quantiles(&m->pred, &m->regimes, ctx, horizons, n_horizons, levels, n_levels, prediction_seed(rt->seed, ctx), work, V_q, A_q, n_reached);
}
