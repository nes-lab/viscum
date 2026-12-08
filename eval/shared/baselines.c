/* ============================================================
 * baselines.c - Reference predictors (host and device)
 * ============================================================ */

#include <string.h>
#include <math.h>

#include "baselines.h"
#include "metrics.h"            /* EVAL_LEVEL_VALUES: levels of the error quantiles */

_Static_assert(N_BASELINE_IDS == N_BASELINES, "N_BASELINES: one per baseline_id_t (config_shared.h)");
_Static_assert(BASE_MLP == N_SPREAD_BASELINES, "N_SPREAD_BASELINES: baselines before the MLP (config_shared.h)");
_Static_assert(METHOD_PERSIST == 1u + BASE_PERSISTENCE, "METHOD_PERSIST: method of the persistence (config_shared.h)");

static const char *const NAMES[N_BASELINES] = {
    "persistence", "ar", "ewma", "mlp"
};

const char *baseline_name(baseline_id_t id)
{
    return NAMES[id];
}

/* ---------------- MLP ---------------- */

/* Return log(1 + e^z), without overflow. */
static float softplus(float z)
{
    return (z > NN_SOFTPLUS_LINEAR) ? z : log1pf(expf(z));
}

/* Return the value p scaled to [-1, 1] over the training range. */
static float nn_scale(const baseline_nn_t *nn, float p)
{
    return 2.0f * (p - nn->p_min) / nn->p_range - 1.0f;
}

void baseline_nn_step(baseline_context_t *ctx, const baseline_nn_t *nn, float p)
{
    if (nn == NULL) {
        return;
    }
    ctx->nn_sum += p;
    if (++ctx->nn_count < nn->block_samples) {
        return;
    }
    ctx->nn_ring[ctx->nn_n % NN_BLOCKS] = ctx->nn_sum / (float)ctx->nn_count;
    ctx->nn_n++;
    ctx->nn_sum   = 0.0f;
    ctx->nn_count = 0u;
}

void baseline_nn_inputs(const baseline_nn_t *nn, const baseline_context_t *ctx, float horizon, float *x)
{
    for (uint32_t k = 0u; k < NN_BLOCKS; k++) {
        x[k] = nn_scale(nn, ctx->nn_ring[(ctx->nn_n + k) % NN_BLOCKS]);  /* oldest block first */
    }
    x[NN_BLOCKS]      = nn_scale(nn, ctx->p);
    x[NN_BLOCKS + 1u] = horizon / nn->h_max;
}

/* out[rows] = dense layer w ([rows][cols] then biases) on in[cols], tanh if act; return the next layer. */
static const float *nn_dense(const float *w, const float *in, uint32_t rows, uint32_t cols, bool act, float *out)
{
    const float *bias = w + rows * cols;
    for (uint32_t r = 0u; r < rows; r++) {
        float s = bias[r];
        for (uint32_t c = 0u; c < cols; c++) {
            s += w[r * cols + c] * in[c];
        }
        out[r] = act ? tanhf(s) : s;
    }
    return bias + rows;
}

/* Normalised quantiles q[NN_OUTPUTS] of inputs x; a1, a2: nn->hidden floats of scratch. */
static void nn_forward(const baseline_nn_t *nn, const float *x, float *a1, float *a2, float *q)
{
    /* --- Run the two tanh layers, then the linear output layer --- */
    const uint32_t hd = nn->hidden;
    const float *w = nn_dense(nn->w, x, hd, NN_INPUTS, true, a1);
    w = nn_dense(w, a1, hd, hd, true, a2);
    (void)nn_dense(w, a2, NN_OUTPUTS, hd, false, q);

    /* --- Per half: first quantile, then softplus gaps (non-decreasing) --- */
    for (uint32_t half = 0u; half < NN_OUTPUTS; half += EVAL_LEVELS) {
        for (uint32_t k = 1u; k < EVAL_LEVELS; k++) {
            q[half + k] = q[half + k - 1u] + softplus(q[half + k]);
        }
    }
}

/* ---------------- Streaming context ---------------- */

void baseline_context_fresh(baseline_context_t *ctx, float p)
{
    (void)memset(ctx, 0, sizeof(*ctx));
    ctx->p = p;
    ctx->ewma = p;
    for (uint32_t j = 0u; j < AR_MAX_ORDER; j++) {
        ctx->hist[j] = p;
    }
    for (uint32_t k = 0u; k < NN_BLOCKS; k++) {
        ctx->nn_ring[k] = p;
    }
}

void baseline_context_update(baseline_context_t *ctx, const baselines_t *b, float p)
{
    /* --- Push the sample (lost: repeat the last one) into the AR history, EWMA and MLP blocks --- */
    p = isnan(p) ? ctx->p : p;
    ctx->p = p;
    (void)memmove(&ctx->hist[1], &ctx->hist[0], (AR_MAX_ORDER - 1u) * sizeof(ctx->hist[0]));
    ctx->hist[0] = p;
    ctx->ewma += b->ewma_alpha * (p - ctx->ewma);
    baseline_nn_step(ctx, b->nn, p);
}

/* ---------------- Point forecasts ---------------- */

void baseline_point(const baselines_t *b, const baseline_context_t *ctx, baseline_id_t id, uint32_t h, float horizon, float *value, float *acc)
{
    /* --- Persistence: hold the last value up to the horizon --- */
    if (id == BASE_PERSISTENCE) {
        *value = ctx->p;
        *acc   = ctx->p * horizon;
        return;
    }

    /* --- EWMA: hold the smoothed value up to the horizon --- */
    if (id == BASE_EWMA) {
        *value = ctx->ewma;
        *acc   = ctx->ewma * horizon;
        return;
    }

    /* --- AR: mean plus coefficients times the history deviations --- */
    float v = b->ar_mean, a = b->ar_mean * horizon;
    for (uint32_t j = 0u; j < b->ar_order; j++) {
        float dev = ctx->hist[j] - b->ar_mean;
        v += b->ar_value[h][j] * dev;
        a += b->ar_acc[h][j] * dev;
    }
    *value = v;
    *acc   = a;
}

/* ---------------- Prediction ---------------- */

/* Quantile at level u of q[EVAL_LEVELS] (linear interpolation, clamped outside). */
static float level_quantile(const float *q, float u)
{
    if (u <= EVAL_LEVEL_VALUES[0]) {
        return q[0];
    }
    for (uint32_t k = 1u; k < EVAL_LEVELS; k++) {
        if (u <= EVAL_LEVEL_VALUES[k]) {
            float f = (u - EVAL_LEVEL_VALUES[k - 1u]) / (EVAL_LEVEL_VALUES[k] - EVAL_LEVEL_VALUES[k - 1u]);
            return q[k - 1u] + f * (q[k] - q[k - 1u]);
        }
    }
    return q[EVAL_LEVELS - 1u];
}

/* MLP quantiles (as baseline_quantiles). */
static void nn_quantiles(const baseline_nn_t *nn, const baseline_context_t *ctx, float horizon, const float *levels, uint32_t n_levels, float *V_q, float *A_q)
{
    float x[NN_INPUTS], a1[NN_MAX_HIDDEN], a2[NN_MAX_HIDDEN], q[NN_OUTPUTS];
    baseline_nn_inputs(nn, ctx, horizon, x);
    nn_forward(nn, x, a1, a2, q);
    for (uint32_t l = 0u; l < n_levels; l++) {
        if (V_q != NULL) {
            V_q[l] = nn->p_min + nn->p_range * level_quantile(q, levels[l]);
        }
        if (A_q != NULL) {
            A_q[l] = (nn->p_min + nn->p_range * level_quantile(&q[EVAL_LEVELS], levels[l])) * horizon;  /* mean value times the horizon */
        }
    }
}

void baseline_quantiles(const baselines_t *b, const baseline_context_t *ctx, baseline_id_t id, uint32_t h, float horizon, const float *levels, uint32_t n_levels, float *V_q, float *A_q)
{
    /* --- Predict the quantiles directly with the MLP --- */
    if (id == BASE_MLP) {
        nn_quantiles(b->nn, ctx, horizon, levels, n_levels, V_q, A_q);
        return;
    }

    /* --- Add the error quantiles to the point forecast --- */
    float v, a;
    baseline_point(b, ctx, id, h, horizon, &v, &a);
    for (uint32_t l = 0u; l < n_levels; l++) {
        if (V_q != NULL) {
            V_q[l] = v + level_quantile(b->spread[id].q_value[h], levels[l]);
        }
        if (A_q != NULL) {
            A_q[l] = a + level_quantile(b->spread[id].q_acc[h], levels[l]);
        }
    }
}

/* ---------------- Characteristics ---------------- */

uint32_t baseline_scratch(const baselines_t *b, baseline_id_t id)
{
    if (id == BASE_MLP) {
        return (NN_INPUTS + 2u * b->nn->hidden + NN_OUTPUTS) * (uint32_t)sizeof(float);  /* inputs, hidden layers, outputs (stack) */
    }
    return 0u;
}

void baseline_memory(const baselines_t *b, baseline_id_t id, uint32_t *rom, uint32_t *ram)
{
    const uint32_t f = (uint32_t)sizeof(float);
    uint32_t tables = 2u * b->n_horizons * EVAL_LEVELS * f;  /* error quantiles */
    uint32_t scratch = baseline_scratch(b, id);
    switch (id) {
    case BASE_PERSISTENCE:                  /* last value */
        *rom = tables;
        *ram = f;
        break;
    case BASE_AR:                           /* mean, coefficients per horizon; history */
        *rom = tables + (1u + 2u * b->n_horizons * b->ar_order) * f;
        *ram = b->ar_order * f;
        break;
    case BASE_EWMA:                         /* alpha; smoothed value */
        *rom = tables + f;
        *ram = f;
        break;
    case BASE_MLP:                          /* weights, sizes and normalisation; last value, blocks */
        *rom = (NN_WEIGHTS(b->nn->hidden) + 5u) * f;
        *ram = (1u + 3u + NN_BLOCKS) * f + scratch;
        break;
    default:
        *rom = 0u;
        *ram = 0u;
        break;
    }
}
