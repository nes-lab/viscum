/* ============================================================
 * viscum_prediction.h - Motif sequence prediction (on-device)
 *
 * A prediction gives the distribution of the value at each horizon, and of the value accumulated from now to that horizon (the energy, if the value is a power).
 * It proceeds in four steps:
 *  1. weigh the regime exemplars by how well they match the motif in progress;
 *  2. predict the next regimes from the labels of the last motifs (n-grams);
 *  3. sample paths of motifs up to the horizons (quasi-Monte Carlo, Sobol sequence);
 *  4. summarise the paths by quantiles at the levels chosen by the caller.
 * The model content is learnt offline (viscum_training.h).
 * ============================================================ */

#ifndef VISCUM_PREDICTION_H
#define VISCUM_PREDICTION_H

#include <stdint.h>
#include <stdbool.h>

#include "viscum_regime.h"
#include "viscum_ngram.h"

/* Prediction settings. */
typedef struct {
    uint8_t  hist_order;                    /* max number of past labels used to predict the next regime */
    uint32_t n_samples;                     /* paths per prediction, <= VISCUM_PRED_MAX_SAMPLES */
    uint32_t ngram_min_obs;                 /* histories observed fewer times are ignored, and a shorter one is used */
    float    sigma;                         /* tolerance of the match between the motif in progress and the exemplars (value units) */
    float    offset_tau;                    /* time constant (s) of the convergence of the paths to the regime mean; 0: no convergence */
} viscum_pred_cfg_t;

/* Distribution of the observation residual, i.e. the measured value minus the motif value.
 * Each path adds one random draw of it to its value at the horizon.
 * q holds n quantiles at evenly spaced levels from 0 to 1, and draws interpolate linearly between them.
 * n = 0 disables the residual. */
typedef struct {
    uint32_t n;
    float    q[VISCUM_RESID_POINTS];        /* increasing */
} viscum_resid_t;

/* State of the trace at the time of the prediction. */
typedef struct {
    uint8_t hist[VISCUM_NGRAM_MAX_ORDER];   /* labels of the last closed motifs, oldest first */
    uint8_t hist_len;
    float   elapsed;                        /* time since the start of the motif in progress (s) */
    float   elapsed_min;                    /* the motif in progress lasts at least this long: it may have ended at a peak not yet confirmed */
    uint8_t n_prefix;
    float   prefix[VISCUM_PREFIX_POINTS];   /* motif in progress, sampled at n_prefix evenly spaced times on [0, elapsed] */
    float   p_now;                          /* last measured value */
} viscum_pred_ctx_t;

/* Predictor: settings and model content learnt offline. */
typedef struct {
    viscum_pred_cfg_t    cfg;
    float                p_min;             /* value range of the training trace: paths are clamped to it (-INFINITY/INFINITY: no clamping) */
    float                p_max;
    viscum_resid_t       resid;
    uint32_t             unigram[VISCUM_MAX_REGIMES];  /* count of each label, used when no history is usable */
    viscum_ngram_table_t ngrams;
    viscum_ngram_compact_t compact;         /* used instead of ngrams if compact.keys != NULL */
} viscum_predictor_t;

/* Set up an empty predictor with settings cfg, and its n-gram hash table in storage, which must hold n_entries viscum_ngram_t.
 * The value range is unbounded until the caller sets p_min and p_max.
 * Returns false if an argument or a setting is invalid. */
bool     viscum_pred_init(viscum_predictor_t *pred, const viscum_pred_cfg_t *cfg, void *storage, uint32_t n_entries);

/* Sort x[n] in increasing order. */
void     viscum_sort(float *x, uint32_t n);

/* Quantile at level q (in [0, 1]) of the sorted values x[n], interpolating linearly between them.
 * Needs n >= 1. */
float    viscum_quantile(const float *x, uint32_t n, float q);

/* Advance the xorshift32 generator in *state and return its new value.
 * *state must not be 0. */
uint32_t viscum_rng_next(uint32_t *state);

/* Draw a uniform float in [0, 1) from the xorshift32 generator in *state. */
float    viscum_rng_uniform(uint32_t *state);

/* Sample n_paths motif paths and return, for each path, its value and accumulated value at each horizon.
 * Use it for decisions that need the paths themselves; viscum_pred_quantiles only keeps the quantiles.
 * Path s depends only on seed and s, not on the horizons nor n_paths: the first k paths are the same for any n_paths >= k.
 * Arguments:
 *  - horizons[n_horizons]: times from now (s), non-decreasing;
 *  - n_paths: in [1, cfg.n_samples], best a power of 2 (the Sobol points are then balanced);
 *  - decay[n_horizons]: scratch buffer;
 *  - V_paths and A_paths: VISCUM_PRED_PATH_FLOATS(n_paths, n_horizons) floats each, receive the value and accumulated value of path s at horizon h in [h * n_paths + s];
 *    NAN if the path stops before h (VISCUM_PRED_MAX_DEPTH motifs reached);
 *    V_paths may be NULL to skip the values (cheaper, same A_paths).
 * Returns false if an argument is invalid. */
bool     viscum_pred_paths(const viscum_predictor_t *pred, const viscum_regime_set_t *rs, const viscum_pred_ctx_t *ctx, const float *horizons, uint32_t n_horizons, uint32_t seed, uint32_t n_paths, float *decay, float *V_paths, float *A_paths);

/* Sample cfg.n_samples paths as viscum_pred_paths does with the same seed, and return the quantiles of the value and accumulated value at each horizon.
 * Each horizon is summarised separately: the dependence between horizons is lost.
 * Arguments:
 *  - horizons[n_horizons]: as in viscum_pred_paths;
 *  - levels[n_levels]: quantile levels in [0, 1], non-decreasing;
 *  - work: scratch buffer of VISCUM_PRED_WORK_FLOATS(cfg.n_samples, n_horizons) floats;
 *  - V_q and A_q: n_horizons * n_levels floats each, receive the quantile at level l of horizon h in [h * n_levels + l];
 *    NAN if no path reached h;
 *    V_q may be NULL to skip the values (cheaper, same A_q);
 *  - n_reached[n_horizons]: number of paths reaching each horizon (below cfg.n_samples only if paths stop early).
 * Returns false if an argument is invalid. */
bool     viscum_pred_quantiles(const viscum_predictor_t *pred, const viscum_regime_set_t *rs, const viscum_pred_ctx_t *ctx, const float *horizons, uint32_t n_horizons, const float *levels, uint32_t n_levels, uint32_t seed, float *work, float *V_q, float *A_q, uint32_t *n_reached);

/* Number of n-grams stored, in the compact table if there is one, else in the hash table. */
uint32_t viscum_pred_count_ngrams(const viscum_predictor_t *pred);

/* Memory (bytes) of the predictor on the device, including its stored n-grams (only the used entries of the hash table). */
uint32_t viscum_pred_memory(const viscum_predictor_t *pred);

#endif /* VISCUM_PREDICTION_H */
