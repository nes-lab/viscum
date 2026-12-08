/* ============================================================
 * baselines.h - Reference predictors (host and device)
 *
 * Four baselines Viscum is compared with:
 *  - persistence, AR(p) and EWMA give a point forecast, spread into quantiles by adding the quantiles of their errors on the calibration part (the last blocks of the training part);
 *  - an MLP predicts the quantiles directly.
 * In the result tables, baseline id is method 1 + id (method 0 is Viscum).
 * The baselines are fitted offline by prepare (baselines_fit.h) at a list of horizons, indexed by h.
 * They assume regularly spaced samples.
 * ============================================================ */

#ifndef BASELINES_H
#define BASELINES_H

#include <stdint.h>
#include <stdbool.h>

#include "config_shared.h"

typedef enum {
    BASE_PERSISTENCE = 0,
    BASE_AR,
    BASE_EWMA,
    BASE_MLP,
    N_BASELINE_IDS
} baseline_id_t;

/* Error quantiles of one point-forecast baseline, at the levels EVAL_LEVEL_VALUES, for each fitted horizon h.
 * Error = truth minus point forecast, for the value (q_value) and for the accumulated value (q_acc). */
typedef struct {
    float q_value[BASE_MAX_HORIZONS][EVAL_LEVELS];
    float q_acc[BASE_MAX_HORIZONS][EVAL_LEVELS];
} baseline_spread_t;

/* MLP with two tanh hidden layers: NN_INPUTS -> hidden -> hidden -> NN_OUTPUTS.
 * Inputs: NN_BLOCKS block means of the recent values and the last value, all scaled to [-1, 1] over the training range, then horizon / h_max.
 * Outputs: EVAL_LEVELS quantiles of the value, then EVAL_LEVELS quantiles of the mean value up to the horizon, both normalised by the training range.
 * Each half gives its first quantile, then the gaps to the next ones through a softplus, so the quantiles never decrease.
 * The horizon is an input, so one network serves every horizon grid.
 * w holds NN_WEIGHTS(hidden) floats, layer by layer: a [rows][cols] weight matrix, then its biases. */
typedef struct {
    uint32_t     hidden;                    /* units per hidden layer */
    uint32_t     block_samples;             /* samples averaged in one input block */
    float        p_min;                     /* training value range: [p_min, p_min + p_range] */
    float        p_range;
    float        h_max;                     /* longest horizon (s), scales the horizon input */
    const float *w;
} baseline_nn_t;

/* State of every baseline, updated with each sample. */
typedef struct {
    float    p;                             /* last value (persistence) */
    float    hist[AR_MAX_ORDER];            /* AR: last values, newest first */
    float    ewma;                          /* EWMA: smoothed value */
    /* --- MLP --- */
    float    nn_sum;                        /* sum of the samples of the block in progress */
    uint32_t nn_count;                      /* number of samples in the block in progress */
    uint32_t nn_n;                          /* number of blocks completed so far */
    float    nn_ring[NN_BLOCKS];            /* means of the last completed blocks (ring buffer) */
} baseline_context_t;

/* Fitted baselines. */
typedef struct {
    float    period;                        /* sampling period (s) */
    uint32_t n_horizons;                    /* number of fitted horizons */
    /* --- AR(p) --- */
    uint32_t ar_order;
    float    ar_mean;
    float    ar_value[BASE_MAX_HORIZONS][AR_MAX_ORDER];  /* coefficients at horizon h: value forecast = mean + sum of coefficient * (past value - mean) */
    float    ar_acc[BASE_MAX_HORIZONS][AR_MAX_ORDER];    /* same for the accumulated value */
    /* --- EWMA --- */
    float    ewma_tau;                      /* time constant (s) */
    float    ewma_alpha;                    /* weight of a new sample: 1 - exp(-period / tau) */
    /* --- MLP (predicts quantiles directly, so it has no error spread) --- */
    const baseline_nn_t *nn;
    baseline_spread_t spread[N_SPREAD_BASELINES];  /* error quantiles of each baseline before the MLP */
} baselines_t;

/* Short name of baseline id, as printed in reports and result files. */
const char *baseline_name(baseline_id_t id);

/* Reset the context as if the signal had always been at p: flat AR history, EWMA and MLP blocks at p.
 * Then pass every sample to baseline_context_update, starting with the one of value p. */
void baseline_context_fresh(baseline_context_t *ctx, float p);

/* Update the context with a new sample of value p.
 * A lost sample (p = NAN) is replaced by the last value. */
void baseline_context_update(baseline_context_t *ctx, const baselines_t *b, float p);

/* Predict, for baseline id, the quantiles at levels[n_levels] of the value (into V_q) and of the accumulated value (into A_q) at horizon h.
 * h is the index of the horizon among the fitted ones, and horizon its value (s).
 * Levels between the fitted levels EVAL_LEVEL_VALUES are interpolated linearly; levels outside them get the extreme quantile.
 * V_q or A_q may be NULL to skip it. */
void baseline_quantiles(const baselines_t *b, const baseline_context_t *ctx, baseline_id_t id, uint32_t h, float horizon, const float *levels, uint32_t n_levels, float *V_q, float *A_q);

/* Memory (bytes) of baseline id on the device, counting only the used part of the arrays.
 * *rom gets the parameters, read-only once fitted.
 * *ram gets the context updated with each sample, plus the stack scratch of one prediction (baseline_scratch). */
void baseline_memory(const baselines_t *b, baseline_id_t id, uint32_t *rom, uint32_t *ram);

/* Stack scratch (bytes) of one prediction of baseline id: the MLP layers, 0 for the other baselines. */
uint32_t baseline_scratch(const baselines_t *b, baseline_id_t id);

/* ---------------- Internals shared with the fit (baselines_fit.h, host only) ---------------- */

/* MLP: add the sample p to the block in progress, and close the block once it holds nn->block_samples samples.
 * Does nothing if nn is NULL. */
void     baseline_nn_step(baseline_context_t *ctx, const baseline_nn_t *nn, float p);

/* MLP: write the NN_INPUTS inputs of the network for the context and the horizon (s) to x. */
void     baseline_nn_inputs(const baseline_nn_t *nn, const baseline_context_t *ctx, float horizon, float *x);

/* Point forecast of the value (into *value) and of the accumulated value (into *acc) at horizon index h, horizon (s).
 * For persistence, AR and EWMA only, not for the MLP. */
void     baseline_point(const baselines_t *b, const baseline_context_t *ctx, baseline_id_t id, uint32_t h, float horizon, float *value, float *acc);

#endif /* BASELINES_H */
