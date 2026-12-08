/* ============================================================
 * viscum_prediction.c - Motif sequence prediction (on-device)
 *
 * Microcontroller choices:
 *  - no allocation, no path storage: paths sampled one at a time;
 *  - the prefix is matched on the 8-bit exemplars without decoding, abandoned past VISCUM_POSTERIOR_CUTOFF;
 *  - a next motif is decoded only if a horizon falls in it;
 *  - Sobol points in Gray code order (one XOR per dimension).
 * ============================================================ */

#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "viscum_prediction.h"

/* ---------------- Random sampling ---------------- */

uint32_t viscum_rng_next(uint32_t *state)
{
    uint32_t x = *state;
    x ^= x << VISCUM_XORSHIFT_A;
    x ^= x >> VISCUM_XORSHIFT_B;
    x ^= x << VISCUM_XORSHIFT_C;
    *state = x;
    return x;
}

/* Uniform in [0, 1) from the high bits of a 32-bit draw (exact float). */
static float uniform_of(uint32_t x)
{
    return (float)(x >> (32u - VISCUM_UNIFORM_BITS)) * (1.0f / (float)(1ul << VISCUM_UNIFORM_BITS));
}

float viscum_rng_uniform(uint32_t *state)
{
    return uniform_of(viscum_rng_next(state));
}

/* Initial (non-zero) state of stream `stream` of path s: independent of the other paths and of the horizons. */
static uint32_t rng_path_state(uint32_t seed, uint32_t s, uint32_t stream)
{
    uint32_t x = seed ^ (s * VISCUM_GOLDEN_GAMMA) ^ (stream * VISCUM_MURMUR3_C1);  /* spread by odd multipliers */
    x ^= x >> VISCUM_MURMUR3_SHIFT_A;           /* murmur3 finaliser */
    x *= VISCUM_MURMUR3_C1;
    x ^= x >> VISCUM_MURMUR3_SHIFT_B;
    x *= VISCUM_MURMUR3_C2;
    x ^= x >> VISCUM_MURMUR3_SHIFT_A;
    return (x != 0u) ? x : VISCUM_GOLDEN_GAMMA;  /* xorshift cannot leave 0 */
}

/* Sobol direction numbers, Joe & Kuo (new-joe-kuo-6.21201): m_b of dimension d at [d * VISCUM_SOBOL_BITS + b], direction m_b << (31 - b); dimension 0 = van der Corput.
 * Flat and unsized so its size is checked below (a 2D table would silently pad short rows with zeros). */
static const uint16_t sobol_m[] = {
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 3, 5, 15, 17, 51, 85, 255, 257, 771, 1285, 3855, 4369, 13107, 21845, 65535,
    1, 3, 3, 9, 29, 23, 71, 197, 209, 627, 1907, 1369, 4109, 12327, 12407, 36949,
    1, 3, 1, 5, 31, 29, 81, 147, 433, 149, 719, 3693, 3841, 11523, 16641, 49925,
    1, 1, 1, 11, 31, 55, 61, 157, 181, 191, 1291, 3851, 6993, 7153, 16561, 16571,
    1, 1, 3, 3, 25, 9, 43, 251, 449, 449, 1347, 323, 5081, 14281, 23403, 35771,
    1, 3, 5, 13, 11, 37, 31, 227, 381, 143, 241, 3889, 2255, 6625, 15395, 33895,
    1, 1, 5, 5, 17, 9, 9, 45, 237, 633, 65, 1601, 5701, 8005, 32593, 47689,
    1, 1, 5, 5, 5, 53, 53, 113, 113, 353, 1873, 785, 4885, 533, 24853, 58661,
    1, 1, 7, 11, 19, 37, 69, 91, 103, 871, 913, 1009, 6199, 10683, 10691, 10741,
    1, 1, 5, 1, 1, 27, 79, 35, 175, 695, 1021, 2333, 2353, 13237, 17413, 11279,
    1, 1, 1, 3, 11, 43, 75, 43, 425, 37, 1813, 1317, 2501, 12743, 12623, 4711,
    1, 3, 5, 5, 31, 35, 113, 51, 31, 133, 1197, 1511, 6913, 1801, 23819, 61239,
    1, 3, 3, 9, 7, 49, 33, 163, 483, 681, 2023, 2129, 7169, 5123, 11267, 21513,
    1, 1, 1, 15, 21, 21, 77, 157, 61, 371, 1001, 2257, 1169, 7281, 30161, 30175,
    1, 3, 1, 13, 27, 49, 35, 133, 331, 475, 1389, 1707, 1461, 10927, 1749, 31409,
    1, 1, 1, 15, 7, 5, 123, 103, 287, 321, 1109, 255, 597, 11005, 32341, 10491,
    1, 3, 1, 15, 13, 25, 27, 109, 131, 897, 1687, 2495, 413, 5311, 11701, 12211,
    1, 1, 5, 5, 19, 61, 87, 187, 463, 599, 225, 3331, 7029, 5501, 32705, 8641,
    1, 3, 7, 11, 23, 15, 103, 65, 67, 327, 75, 2135, 7759, 9127, 12289, 28675,
    1, 3, 7, 13, 13, 15, 69, 81, 339, 887, 733, 925, 4799, 5557, 1281, 37123,
    1, 1, 3, 13, 7, 35, 63, 113, 401, 19, 221, 2999, 2387, 12527, 21249, 27905,
    1, 3, 5, 9, 1, 25, 53, 137, 331, 813, 193, 2777, 5617, 7357, 4801, 2883,
    1, 3, 1, 13, 9, 35, 107, 57, 427, 201, 1429, 1825, 2683, 8371, 26049, 18243,
    1, 3, 1, 5, 27, 61, 31, 149, 287, 245, 1945, 751, 5561, 643, 17809, 19187,
    1, 1, 5, 11, 19, 41, 61, 213, 5, 385, 655, 2183, 4485, 4593, 1521, 44401,
    1, 3, 5, 3, 3, 13, 69, 157, 207, 521, 519, 1551, 4649, 2641, 5809, 49075,
    1, 1, 7, 13, 1, 19, 1, 181, 109, 779, 161, 117, 895, 5133, 9297, 44177,
    1, 3, 7, 5, 13, 19, 59, 247, 109, 861, 1087, 3827, 5237, 13649, 4565, 5447,
    1, 1, 3, 9, 25, 29, 41, 3, 471, 445, 803, 3503, 755, 2655, 21197, 64125,
    1, 3, 5, 13, 23, 1, 55, 151, 485, 951, 155, 1481, 7019, 3193, 1261, 52263,
    1, 3, 7, 3, 13, 59, 17, 43, 109, 629, 849, 359, 2493, 3267, 18869, 33359,
};
_Static_assert(sizeof(sobol_m) / sizeof(sobol_m[0]) == VISCUM_SOBOL_DIMS * VISCUM_SOBOL_BITS, "Sobol table: VISCUM_SOBOL_DIMS rows of VISCUM_SOBOL_BITS direction numbers");

/* Uniforms of one path: shifted Sobol point, then xorshift. */
typedef struct {
    const uint32_t *point;                  /* [VISCUM_SOBOL_DIMS] */
    uint32_t        dim;
    uint32_t        rng;                    /* xorshift state */
} path_draw_t;

/* Point of path s >= 1 from that of s - 1, in place (Gray code: XOR the direction number of the lowest set bit of s). */
static void sobol_next(uint32_t *point, uint32_t s)
{
    uint32_t b = 0u;
    while ((s & 1u) == 0u) {
        s >>= 1;
        b++;
    }

    for (uint32_t d = 0u; d < VISCUM_SOBOL_DIMS; d++) {
        point[d] ^= (uint32_t)sobol_m[d * VISCUM_SOBOL_BITS + b] << (31u - b);
    }
}

/* Next uniform of a path. */
static float rng_uniform(path_draw_t *state)
{
    uint32_t x;
    if (state->dim < VISCUM_SOBOL_DIMS) {
        x = state->point[state->dim++];
    } else {
        x = viscum_rng_next(&state->rng);
    }
    return uniform_of(x);
}

/* Draw an index from unnormalised probs[n]; n if all are zero. */
static uint32_t rng_categorical(path_draw_t *state, const float *probs, uint32_t n)
{
    float total = 0.0f;
    for (uint32_t c = 0u; c < n; c++) {
        total += probs[c];
    }
    if (total <= 0.0f) {
        return n;
    }
    float u = rng_uniform(state) * total;
    uint32_t last = n;
    for (uint32_t c = 0u; c < n; c++) {
        if (probs[c] <= 0.0f) {
            continue;
        }
        last = c;
        if (u < probs[c]) {
            return c;
        }
        u -= probs[c];
    }
    return last;  /* rounding */
}

/* Draw an index from cumulative weights cdf[n] (binary search). */
static uint32_t rng_cumulative(path_draw_t *state, const float *cdf, uint32_t n)
{
    float u = rng_uniform(state) * cdf[n - 1u];
    uint32_t lo = 0u, hi = n - 1u;
    while (lo < hi) {
        uint32_t mid = (lo + hi) / 2u;
        if (cdf[mid] > u) {
            hi = mid;
        } else {
            lo = mid + 1u;
        }
    }
    return lo;
}

/* Draw an observation residual (0 if none learnt). */
static float resid_sample(const viscum_resid_t *rs, path_draw_t *state)
{
    return (rs->n > 0u) ? viscum_quantile(rs->q, rs->n, rng_uniform(state)) : 0.0f;
}

/* ---------------- Lifecycle ---------------- */

bool viscum_pred_init(viscum_predictor_t *pred, const viscum_pred_cfg_t *cfg, void *storage, uint32_t n_entries)
{
    if (pred == NULL || cfg == NULL ||
        cfg->hist_order == 0u || cfg->hist_order > VISCUM_NGRAM_MAX_ORDER ||
        cfg->n_samples == 0u || cfg->n_samples > VISCUM_PRED_MAX_SAMPLES ||
        !(cfg->sigma > 0.0f) || !(cfg->offset_tau >= 0.0f)) {
        return false;
    }
    (void)memset(pred, 0, sizeof(*pred));
    pred->cfg   = *cfg;
    pred->p_min = -INFINITY;
    pred->p_max = INFINITY;
    return viscum_ngram_init(&pred->ngrams, storage, n_entries);
}

uint32_t viscum_pred_count_ngrams(const viscum_predictor_t *pred)
{
    return (pred->compact.keys != NULL) ? pred->compact.n : pred->ngrams.used;
}

uint32_t viscum_pred_memory(const viscum_predictor_t *pred)
{
    if (pred->compact.keys != NULL) {
        return (uint32_t)sizeof(*pred) + pred->compact.n * ((uint32_t)sizeof(uint16_t) + pred->compact.n_regimes);
    }
    return (uint32_t)sizeof(*pred) + pred->ngrams.used * (uint32_t)sizeof(viscum_ngram_t);
}

/* ---------------- Next label ---------------- */

/* Unnormalised next-label weights probs[label - 1], with back-off: counts after the longest context seen >= ngram_min_obs times, else the unigram.
 * Return their total. */
static float next_weights(const viscum_predictor_t *pred, uint32_t n_regimes, const uint8_t *hist, uint32_t hist_len, float *probs)
{
    /* --- Back off from the longest context to the first usable one --- */
    const uint16_t *cnts   = NULL;          /* hash table: 16-bit counts */
    const uint8_t  *cnts8  = NULL;          /* compact table: 8-bit counts */
    bool            compact = (pred->compact.keys != NULL);
    uint32_t max_order = (hist_len < pred->cfg.hist_order) ? hist_len : pred->cfg.hist_order;
    for (uint32_t order = max_order; order > 0u && cnts == NULL && cnts8 == NULL; order--) {
        const uint8_t *h = &hist[hist_len - order];
        if (compact) {
            cnts8 = viscum_ngram_compact_lookup(&pred->compact, h, (uint8_t)order);
            continue;
        }
        const viscum_ngram_t *e = viscum_ngram_lookup(&pred->ngrams, h, (uint8_t)order);
        if (viscum_ngram_usable(e, pred->cfg.ngram_min_obs)) {
            cnts = e->obs_cnts;
        }
    }

    /* --- Counts of the context as weights --- */
    float total = 0.0f;
    for (uint32_t c = 0u; c < n_regimes; c++) {
        if (cnts8 != NULL) {
            probs[c] = (c < pred->compact.n_regimes) ? (float)cnts8[c] : 0.0f;
        } else {
            probs[c] = (cnts != NULL) ? (float)cnts[c] : (float)pred->unigram[c];
        }
        total += probs[c];
    }

    return total;
}

/* Normalised next_weights. */
static void next_probs(const viscum_predictor_t *pred, uint32_t n_regimes, const uint8_t *hist, uint32_t hist_len, float *probs)
{
    float total = next_weights(pred, n_regimes, hist, hist_len, probs);
    for (uint32_t c = 0u; c < n_regimes; c++) {
        probs[c] = (total > 0.0f) ? probs[c] / total : 0.0f;
    }
}

/* ---------------- Motif in progress ---------------- */

/* Regime index of exemplar j (exemplars are contiguous, in regime order). */
static uint32_t exemplar_regime(const viscum_regime_set_t *rs, uint32_t j)
{
    uint32_t c = 0u;
    while (c + 1u < rs->n_regimes && j >= (uint32_t)rs->regimes[c].ex_first + rs->regimes[c].ex_count) {
        c++;
    }
    return c;
}

/* Mean squared gap between the relative prefix rel[] and the relative exemplar, interpolated on its 8-bit levels without decoding.
 * Prefix point k sits at k * dpos on the exemplar grid (no division).
 * INFINITY once above bound. */
static float exemplar_msd(const viscum_exemplar_t *ex, const float *rel, uint32_t n_prefix, float dpos, float shape_step, float bound)
{
    float bound_sum = bound * (float)n_prefix;
    float q0 = (float)ex->shape[0];
    float msd = 0.0f;
    for (uint32_t k = 0u; k < n_prefix; k++) {
        float pos = (float)k * dpos;
        float q;
        if (pos >= (float)(VISCUM_MOTIF_POINTS - 1u)) {
            q = (float)ex->shape[VISCUM_MOTIF_POINTS - 1u];
        } else {
            uint32_t i = (uint32_t)pos;
            q = (float)ex->shape[i] + (pos - (float)i) * ((float)ex->shape[i + 1u] - (float)ex->shape[i]);
        }
        float d = rel[k] - shape_step * (q - q0);
        msd += d * d;
        if (msd > bound_sum) {
            return INFINITY;
        }
    }
    return msd / (float)n_prefix;
}

/* Cumulative posterior cdf[n_exemplars] of the motif in progress; false if no exemplar is still running (cdf then follows the weights).
 * Posterior of j = prior (regime prob * weight in regime) times the likelihood relative to the closest exemplar, exp(-(msd_j - msd_min) / (2 sigma^2)) <= 1: no over/underflow.
 * Gaps beyond msd_min + msd_cut (ratio < exp(-VISCUM_POSTERIOR_CUTOFF)) get weight 0 and their computation is abandoned early. */
static bool prefix_posterior(const viscum_predictor_t *pred, const viscum_regime_set_t *rs, const viscum_pred_ctx_t *ctx, float *cdf)
{
    float probs[VISCUM_MAX_REGIMES];
    next_probs(pred, rs->n_regimes, ctx->hist, ctx->hist_len, probs);

    /* --- Relative prefix, its step on the grid of a duration-1 exemplar --- */
    float rel[VISCUM_PREFIX_POINTS];
    for (uint32_t k = 0u; k < ctx->n_prefix; k++) {
        rel[k] = ctx->prefix[k] - ctx->prefix[0];
    }
    float dpos_unit = (ctx->n_prefix > 1u && rs->dur_step > 0.0f) ? ctx->elapsed * (float)(VISCUM_MOTIF_POINTS - 1u) / ((float)(ctx->n_prefix - 1u) * rs->dur_step) : 0.0f;

    /* --- Gap to every running exemplar (INFINITY: not running or abandoned) --- */
    float inv_2s2 = 0.5f / (pred->cfg.sigma * pred->cfg.sigma);
    float msd_cut = VISCUM_POSTERIOR_CUTOFF / inv_2s2;
    float msd_min = INFINITY;
    uint32_t n = rs->n_exemplars;
    for (uint32_t j = 0u; j < n; j++) {
        cdf[j] = INFINITY;
    }
    for (uint32_t c = 0u; c < rs->n_regimes; c++) {
        const viscum_regime_t *r = &rs->regimes[c];
        if (!(probs[c] > 0.0f)) {
            continue;
        }
        for (uint32_t j = r->ex_first; j < (uint32_t)r->ex_first + r->ex_count; j++) {
            if (!(viscum_regime_duration(rs, j) > ctx->elapsed_min)) {
                continue;  /* ended before elapsed_min */
            }
            const viscum_exemplar_t *ex = &rs->exemplars[j];
            float msd = exemplar_msd(ex, rel, ctx->n_prefix, dpos_unit / (float)ex->duration, rs->shape_step, msd_min + msd_cut);
            cdf[j] = msd;
            msd_min = (msd < msd_min) ? msd : msd_min;
        }
    }
    bool running = (msd_min < INFINITY);

    /* --- Gap to prior times relative likelihood, 0 beyond the cutoff --- */
    for (uint32_t c = 0u; running && c < rs->n_regimes; c++) {
        const viscum_regime_t *r = &rs->regimes[c];
        if (!(probs[c] > 0.0f)) {
            continue;
        }
        float scale = probs[c] / (float)r->ex_weight;
        for (uint32_t j = r->ex_first; j < (uint32_t)r->ex_first + r->ex_count; j++) {
            if (cdf[j] < INFINITY) {
                float x = (cdf[j] - msd_min) * inv_2s2;
                cdf[j] = (x < VISCUM_POSTERIOR_CUTOFF) ? scale * (float)rs->exemplars[j].weight * expf(-x) : 0.0f;
            }
        }
    }

    /* --- Accumulate into cdf (exemplar weights if nothing is running) --- */
    float total = 0.0f;
    for (uint32_t j = 0u; j < n; j++) {
        total += running ? ((cdf[j] < INFINITY) ? cdf[j] : 0.0f) : (float)rs->exemplars[j].weight;
        cdf[j] = total;
    }
    return running;
}

/* ---------------- Motif paths ---------------- */

/* Draw an exemplar of regime r by weight; return its index. */
static uint32_t regime_draw(const viscum_regime_set_t *rs, const viscum_regime_t *r, path_draw_t *state)
{
    const viscum_exemplar_t *ex = &rs->exemplars[r->ex_first];
    float x = rng_uniform(state) * (float)r->ex_weight;
    float acc = (float)ex[0].weight;
    uint32_t k = 0u;
    while (k + 1u < r->ex_count && x >= acc) {
        acc += (float)ex[++k].weight;
    }

    return r->ex_first + k;
}

/* Integral over [0, t] of the chained-level weight (w = its value at t). */
static inline float level_weight_integral(float tau_o, float t, float w)
{
    return (tau_o > 0.0f) ? tau_o * (1.0f - w) : t;
}

/* Draw one path: exemplar j from tau0, then next motifs up to the last horizon.
 * Relative shapes are chained from p_now (level `base`); with offset_tau > 0 the path converges to the regime mean (level `centre`):
 * value = centre + shape + (base - centre) * decay[h].
 * Writes value and accumulated value (before residual) at [h * stride + slot] (V_out may be NULL); returns the horizons reached (fewer at the depth limit). */
static uint32_t sample_path(const viscum_predictor_t *pred, const viscum_regime_set_t *rs, const viscum_pred_ctx_t *ctx, uint32_t j, float tau0, const float *horizons, const float *decay, uint32_t n_horizons, path_draw_t *state, float *V_out, float *A_out, uint32_t stride, uint32_t slot)
{
    /* --- History: context labels, then the label of exemplar j --- */
    uint8_t order = pred->cfg.hist_order;
    uint8_t hist[VISCUM_NGRAM_MAX_ORDER];
    uint8_t hist_len = (ctx->hist_len < order) ? ctx->hist_len : order;
    (void)memcpy(hist, &ctx->hist[ctx->hist_len - hist_len], hist_len);
    viscum_hist_push(hist, &hist_len, order, (uint8_t)(exemplar_regime(rs, j) + 1u));

    /* --- Decode exemplar j, start the path in it at tau --- */
    viscum_motif_t ex;                      /* decoded only if a horizon falls in it */
    viscum_regime_exemplar(rs, j, &ex);
    float area    = rs->areas[j];
    float cum[VISCUM_MOTIF_POINTS];
    viscum_motif_cumulate(&ex, cum);

    const float tau_o = pred->cfg.offset_tau;
    float dur     = ex.duration;
    float tau     = (tau0 < dur) ? tau0 : dur;
    float prim    = viscum_motif_primitive(&ex, cum, tau);
    float base    = ctx->p_now - viscum_motif_value(&ex, tau);
    float centre  = rs->regimes[exemplar_regime(rs, j)].mean - area / dur;
    float covered = 0.0f;
    float w_int   = 0.0f;
    float acc     = 0.0f;
    uint32_t h    = 0u;

    for (uint32_t depth = 0u; depth < VISCUM_PRED_MAX_DEPTH; depth++) {
        /* --- Points of the horizons falling in the current motif --- */
        float rest = dur - tau;
        float gap  = base - centre;
        for (; h < n_horizons && rest >= horizons[h] - covered; h++) {
            float tau_end = tau + (horizons[h] - covered);
            if (V_out != NULL) {
                V_out[h * stride + slot] = centre + viscum_motif_value(&ex, tau_end) + gap * decay[h];
            }
            A_out[h * stride + slot] = acc + centre * (horizons[h] - covered) + (viscum_motif_primitive(&ex, cum, tau_end) - prim) +
                                       gap * (level_weight_integral(tau_o, horizons[h], decay[h]) - w_int);
        }
        if (h == n_horizons) {
            return h;
        }

        /* Accumulate the rest of the current motif */
        if (rest > 0.0f) {
            float end = covered + rest;
            float w_end = level_weight_integral(tau_o, end, (tau_o > 0.0f) ? expf(-end / tau_o) : 1.0f);
            acc    += centre * rest + (area - prim) + gap * (w_end - w_int);
            covered = end;
            w_int   = w_end;
        }

        /* --- Draw the next motif: regime from the n-grams, exemplar by weight --- */
        float probs[VISCUM_MAX_REGIMES];
        (void)next_weights(pred, rs->n_regimes, hist, hist_len, probs);
        uint32_t c = rng_categorical(state, probs, rs->n_regimes);
        if (c >= rs->n_regimes) {
            return h;
        }
        const viscum_regime_t *r = &rs->regimes[c];
        uint32_t jn = regime_draw(rs, r, state);
        dur  = viscum_regime_duration(rs, jn);
        area = rs->areas[jn];
        if (dur >= horizons[h] - covered) {   /* the next horizon falls in it */
            viscum_regime_exemplar(rs, jn, &ex);
            viscum_motif_cumulate(&ex, cum);
        }

        /* Chain: the next motif starts where the current one ends */
        base  += viscum_regime_point(rs, j, VISCUM_MOTIF_POINTS - 1u) - viscum_regime_point(rs, jn, 0u);
        centre = r->mean - area / dur;
        j      = jn;

        tau = 0.0f;
        prim = 0.0f;
        viscum_hist_push(hist, &hist_len, order, (uint8_t)(c + 1u));
    }
    return h;  /* depth limit */
}

/* ---------------- Quantiles ---------------- */

/* qsort comparator of floats. */
static int cmp_float(const void *pa, const void *pb)
{
    float a = *(const float *)pa;
    float b = *(const float *)pb;
    return (a > b) - (a < b);
}

void viscum_sort(float *x, uint32_t n)
{
    qsort(x, n, sizeof(x[0]), cmp_float);
}

float viscum_quantile(const float *x, uint32_t n, float q)
{
    float pos = q * (float)(n - 1u);
    uint32_t k = (uint32_t)pos;
    if (k + 1u >= n) {
        return x[n - 1u];
    }
    return x[k] + (pos - (float)k) * (x[k + 1u] - x[k]);
}

/* Place order statistic k of x[lo..hi] at x[k], smaller values before, larger after (Wirth's selection, a quickselect with Hoare partition).
 * In place, no recursion, O(n) on average, O(n^2) worst case. */
static void select_rank(float *x, int32_t lo, int32_t hi, int32_t k)
{
    while (lo < hi) {
        float pivot = x[k];
        int32_t i = lo, j = hi;
        do {
            while (x[i] < pivot) {
                i++;
            }
            while (pivot < x[j]) {
                j--;
            }
            if (i <= j) {
                float t = x[i];
                x[i] = x[j];
                x[j] = t;
                i++;
                j--;
            }
        } while (i <= j);
        if (j < k) {                        /* k on the right */
            lo = i;
        }
        if (k < i) {                        /* k on the left */
            hi = j;
        }
    }
}

/* Insertion sort (fastest on a few points). */
static void floats_sort(float *x, uint32_t n)
{
    for (uint32_t i = 1u; i < n; i++) {
        float v = x[i];
        uint32_t k = i;
        while (k > 0u && x[k - 1u] > v) {
            x[k] = x[k - 1u];
            k--;
        }
        x[k] = v;
    }
}

/* Quantiles of x[n] (reordered in place) at non-decreasing levels, as viscum_quantile would give on the sorted values.
 * Each level needs only ranks k = floor(q (n - 1)) and k + 1:
 *  - few points, many levels (VISCUM_QUANTILE_SORT_*): sort, interpolate;
 *  - else per level: select rank k in the unplaced part x[lo..n-1]; rank k + 1 is then its minimum (one scan, no second selection).
 * Invariant: x[0..lo-1] are placed, x[lo..n-1] the larger values. */
static void points_quantiles(float *x, uint32_t n, const float *levels, uint32_t n_levels, float *out)
{
    /* --- Few points and many levels: sort, then interpolate --- */
    if (n <= VISCUM_QUANTILE_SORT_MAX_POINTS && VISCUM_QUANTILE_SORT_POINTS_PER_LEVEL * n_levels >= n) {
        floats_sort(x, n);
        for (uint32_t l = 0u; l < n_levels; l++) {
            out[l] = viscum_quantile(x, n, levels[l]);
        }
        return;
    }

    /* --- Otherwise, select the ranks level by level --- */
    uint32_t lo = 0u;
    for (uint32_t l = 0u; l < n_levels; l++) {
        float pos = levels[l] * (float)(n - 1u);
        uint32_t k = (uint32_t)pos;
        k = (k < n - 1u) ? k : n - 1u;
        if (k >= lo) {                      /* not placed yet */
            select_rank(x, (int32_t)lo, (int32_t)n - 1, (int32_t)k);
            lo = k + 1u;
        }
        if (k + 1u >= n) {                  /* level 1: the maximum */
            out[l] = x[n - 1u];
            continue;
        }
        if (k + 1u >= lo) {                 /* rank k + 1: minimum of the rest, to x[lo] */
            uint32_t m = lo;
            for (uint32_t i = lo + 1u; i < n; i++) {
                m = (x[i] < x[m]) ? i : m;
            }
            float t = x[lo];
            x[lo] = x[m];
            x[m] = t;
            lo++;
        }
        out[l] = x[k] + (pos - (float)k) * (x[k + 1u] - x[k]);
    }
}

/* Compute, at each horizon h, the quantiles of the path values and accumulated values that viscum_pred_paths wrote in V_pts and A_pts ([h * n_paths + s]).
 * Paths that stopped before h (NAN) are left out, and the number of paths that reached h goes to n_reached[h].
 * The quantile at level l goes to V_q and A_q at [h * n_levels + l], or NAN if no path reached h.
 * V_pts and A_pts are overwritten (survivors moved to the front, then reordered by the quantile search).
 * V_pts may be NULL: V_q is then left untouched. */
static void horizon_quantiles(float *V_pts, float *A_pts, uint32_t n_paths, uint32_t n_horizons, const float *levels, uint32_t n_levels, float *V_q, float *A_q, uint32_t *n_reached)
{
    for (uint32_t h = 0u; h < n_horizons; h++) {
        /* --- Compact the points of the paths reaching h --- */
        float *V = (V_pts != NULL) ? &V_pts[h * n_paths] : NULL;
        float *A = &A_pts[h * n_paths];
        uint32_t n = 0u;
        for (uint32_t s = 0u; s < n_paths; s++) {
            if (!isnan(A[s])) {
                if (V_pts != NULL) {
                    V[n] = V[s];
                }
                A[n] = A[s];
                n++;
            }
        }
        n_reached[h] = n;

        /* --- NAN if no path reached h, else the quantiles --- */
        if (n == 0u) {
            for (uint32_t l = 0u; l < n_levels; l++) {
                if (V_pts != NULL) {
                    V_q[h * n_levels + l] = NAN;
                }
                A_q[h * n_levels + l] = NAN;
            }
            continue;
        }
        if (V_pts != NULL) {
            points_quantiles(V, n, levels, n_levels, &V_q[h * n_levels]);
        }
        points_quantiles(A, n, levels, n_levels, &A_q[h * n_levels]);
    }
}

bool viscum_pred_paths(const viscum_predictor_t *pred, const viscum_regime_set_t *rs, const viscum_pred_ctx_t *ctx, const float *horizons, uint32_t n_horizons, uint32_t seed, uint32_t n_paths, float *decay, float *V_paths, float *A_paths)
{
    /* --- Check the arguments --- */
    if (pred == NULL || rs == NULL || ctx == NULL || decay == NULL || A_paths == NULL ||
        rs->n_regimes == 0u || rs->n_regimes > VISCUM_MAX_REGIMES ||
        rs->n_exemplars == 0u || rs->n_exemplars > VISCUM_MAX_EXEMPLARS ||
        ctx->n_prefix == 0u || ctx->n_prefix > VISCUM_PREFIX_POINTS ||
        horizons == NULL || n_horizons == 0u || n_paths == 0u || n_paths > pred->cfg.n_samples) {
        return false;
    }

    /* Non-decreasing horizons (!(a >= b) also rejects NaN) */
    for (uint32_t h = 1u; h < n_horizons; h++) {
        if (!(horizons[h] >= horizons[h - 1u])) {
            return false;
        }
    }

    /* --- Posterior of the motif in progress (once per prediction) --- */
    float cdf[VISCUM_MAX_EXEMPLARS];
    bool running = prefix_posterior(pred, rs, ctx, cdf);
    float tau0 = running ? ctx->elapsed : 0.0f;  /* none running: start of an exemplar */

    /* --- Chained-level weight at every horizon (1 without convergence) --- */
    for (uint32_t h = 0u; h < n_horizons; h++) {
        decay[h] = (pred->cfg.offset_tau > 0.0f) ? expf(-horizons[h] / pred->cfg.offset_tau) : 1.0f;
    }

    /* --- Sobol point 0 = the digital shift (carried by the next points) --- */
    uint32_t point[VISCUM_SOBOL_DIMS];
    for (uint32_t d = 0u; d < VISCUM_SOBOL_DIMS; d++) {
        point[d] = rng_path_state(seed, d, VISCUM_STREAM_SOBOL_SHIFT);
    }

    /* --- Quasi-Monte Carlo: draw the paths one at a time --- */
    for (uint32_t s = 0u; s < n_paths; s++) {
        if (s > 0u) {
            sobol_next(point, s);
        }
        path_draw_t state = {point, 0u, rng_path_state(seed, s ^ (s >> 1), VISCUM_STREAM_PATH)};
        uint32_t j = rng_cumulative(&state, cdf, rs->n_exemplars);       /* dimension 0 */
        float resid = resid_sample(&pred->resid, &state);  /* dimension 1 (drawn even without V) */
        uint32_t reached = sample_path(pred, rs, ctx, j, tau0, horizons, decay, n_horizons, &state, V_paths, A_paths, n_paths, s);

        /* Add the residual, NAN beyond the horizons reached, clamp to the training range (no range: fminf/fmaxf ignore the NAN of -inf * 0) */
        for (uint32_t h = 0u; h < n_horizons; h++) {
            float *A = &A_paths[h * n_paths + s];
            /* Accumulated residual follows the chained-level weight; none without convergence (observation noise averages out) */
            float a_resid = (pred->cfg.offset_tau > 0.0f) ? resid * pred->cfg.offset_tau * (1.0f - decay[h]) : 0.0f;
            float a = fminf(fmaxf(*A + a_resid, pred->p_min * horizons[h]), pred->p_max * horizons[h]);
            *A = (h < reached) ? a : NAN;
            if (V_paths != NULL) {
                float *V = &V_paths[h * n_paths + s];
                float v = fminf(fmaxf(*V + resid, pred->p_min), pred->p_max);
                *V = (h < reached) ? v : NAN;
            }
        }
    }
    return true;
}

bool viscum_pred_quantiles(const viscum_predictor_t *pred, const viscum_regime_set_t *rs, const viscum_pred_ctx_t *ctx, const float *horizons, uint32_t n_horizons, const float *levels, uint32_t n_levels, uint32_t seed, float *work, float *V_q, float *A_q, uint32_t *n_reached)
{
    /* --- Check the arguments (viscum_pred_paths checks the rest) --- */
    if (pred == NULL || work == NULL || levels == NULL || n_levels == 0u || A_q == NULL || n_reached == NULL) {
        return false;
    }

    /* Non-decreasing levels in [0, 1] */
    for (uint32_t l = 0u; l < n_levels; l++) {
        if (!(levels[l] >= ((l > 0u) ? levels[l - 1u] : 0.0f)) || !(levels[l] <= 1.0f)) {
            return false;
        }
    }

    /* --- Split work: value points, accumulated points, decay --- */
    uint32_t n_pts = VISCUM_PRED_PATH_FLOATS(pred->cfg.n_samples, n_horizons);
    float *V_pts = (V_q != NULL) ? work : NULL;
    float *A_pts = &work[n_pts];
    float *decay = &work[2u * n_pts];

    /* --- Sample the paths, then the quantiles of every horizon --- */
    if (!viscum_pred_paths(pred, rs, ctx, horizons, n_horizons, seed, pred->cfg.n_samples, decay, V_pts, A_pts)) {
        return false;
    }
    horizon_quantiles(V_pts, A_pts, pred->cfg.n_samples, n_horizons, levels, n_levels, V_q, A_q, n_reached);

    return true;
}
