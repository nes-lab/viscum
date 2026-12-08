/* ============================================================
 * train.c - Offline training pipeline
 * ============================================================ */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "config_prepare.h"
#include "train.h"
#include "viscum_training.h"
#include "viscum_prediction.h"

#if N_REGIMES > VISCUM_MAX_REGIMES
#error "N_REGIMES exceeds VISCUM_MAX_REGIMES"
#endif

static viscum_motif_detector_t det;
static viscum_motif_t  motif_storage[TRAIN_MOTIF_CAPACITY];
static viscum_sample_t buf_storage[TRAIN_BUF_CAPACITY];
static uint32_t        starts[TRAIN_MOTIF_CAPACITY + 1u];
static bool            block_first[TRAIN_MOTIF_CAPACITY + 1u];  /* motif starting a block */
static uint8_t         labels[TRAIN_MOTIF_CAPACITY];
static uint8_t         label_seq[2u * TRAIN_MOTIF_CAPACITY];   /* labels, 0 before the first motif of each block */
static float           feat[TRAIN_MOTIF_CAPACITY * VISCUM_FEAT_DIM];
static uint32_t        order[TRAIN_MOTIF_CAPACITY];
static uint32_t        medoid_work[2u * TRAIN_MOTIF_CAPACITY];
static viscum_ngram_t  ngram_storage[NGRAM_CAPACITY];  /* model memory */
static viscum_ngram_t  ngram_work[NGRAM_WORK_CAPACITY];
static uint16_t        ngram_compact[NGRAM_CAPACITY * (2u + VISCUM_MAX_REGIMES) / 2u];  /* model memory */

static const char *const ABLATION_NAMES[N_ABLATIONS] = {
    "none", "fixed-windows", "no-ngram", "no-prefix", "no-reversion"
};

const char *train_ablation_name(train_ablation_t a)
{
    return ABLATION_NAMES[a];
}

bool train_ablation_parse(const char *name, train_ablation_t *a)
{
    for (uint32_t k = 0u; k < N_ABLATIONS; k++) {
        if (strcmp(name, ABLATION_NAMES[k]) == 0) {
            *a = (train_ablation_t)k;
            return true;
        }
    }
    return false;
}

void train_params_default(train_params_t *prm)
{
    prm->n_regimes     = N_REGIMES;
    prm->n_exemplars   = N_EXEMPLARS;
    prm->medoids       = EXEMPLAR_MEDOIDS;
    prm->hist_order    = HIST_ORDER;
    prm->n_samples     = N_SAMPLES;
    prm->ngram_min_obs = NGRAM_MIN_OBS;
    prm->peak_quantile = PEAK_QUANTILE;
    prm->max_dur       = MOTIF_MAX_DUR;
    prm->sigma         = PREFIX_SIGMA;
    prm->offset_tau    = OFFSET_TAU;
    prm->ngram_compact = NGRAM_COMPACT;
    prm->ablation      = ABLATION_NONE;
}

/* Residuals of samples [s, e] to the shape of motif m (starting at s).
 * Return their count. */
static uint32_t motif_residuals(const trace_t *tr, uint32_t s, uint32_t e, const viscum_motif_t *m, float *res)
{
    float t_s, p_s;
    if (!trace_read(tr, s, &t_s, &p_s)) {
        return 0u;
    }
    uint32_t n = 0u;
    for (uint32_t j = s; j <= e; j++) {
        float t, p;
        if (trace_read(tr, j, &t, &p)) {
            res[n++] = p - viscum_motif_value(m, t - t_s);
        }
    }
    return n;
}

/* Detect the motifs of [0, n_train) and their residuals.
 * A motif closed at sample i ends lag samples before, where the next starts.
 * Detection restarts at each block (the motif in progress is dropped).
 * False on saturation. */
static bool detect_motifs(const trace_t *tr, uint32_t n_train, const viscum_motif_cfg_t *cfg, float *resid, uint32_t *n_motifs, uint32_t *n_resid)
{
    uint32_t n = 0u;
    *n_resid = 0u;

    for (uint32_t i = 0u; i < n_train; i++) {
        /* New block: restart, appending after the stored motifs */
        if (trace_block_first(tr, i) == i) {
            if (!viscum_motif_init(&det, cfg, &motif_storage[n], TRAIN_MOTIF_CAPACITY - n, buf_storage, TRAIN_BUF_CAPACITY)) {
                fprintf(stderr, "motif detection init failed (or TRAIN_MOTIF_CAPACITY saturated)\n");
                return false;
            }
            starts[n] = i;
            block_first[n] = true;
        }

        float t, p;
        uint32_t lag;
        if (!trace_read(tr, i, &t, &p) || !viscum_motif_update(&det, t, p, &lag)) {
            continue;
        }

        /* Motif n closed */
        if (n == TRAIN_MOTIF_CAPACITY) {
            fprintf(stderr, "training motifs saturate TRAIN_MOTIF_CAPACITY\n");
            return false;
        }

        /* Residuals over [starts[n], end]; the next motif starts at end (shared sample) */
        uint32_t end = i - lag;
        *n_resid += motif_residuals(tr, starts[n], end, &motif_storage[n], &resid[*n_resid]);
        starts[++n] = end;
        block_first[n] = false;
    }

    *n_motifs = n;
    return true;
}

/* Train the initialised model; values[n_train], resid[n_train + TRAIN_MOTIF_CAPACITY]. */
static bool train_steps(const trace_t *tr, uint32_t n_train, const train_params_t *prm, viscum_model_t *model, train_result_t *res, float *values, float *resid)
{
    /* --- Compute the value range and the peak threshold --- */
    uint32_t n_val = 0u;
    for (uint32_t i = 0u; i < n_train; i++) {
        float t, p;
        if (trace_read(tr, i, &t, &p)) {
            values[n_val++] = p;
        }
    }
    viscum_sort(values, n_val);

    model->pred.p_min = values[0];
    model->pred.p_max = values[n_val - 1u];
    if (!(model->pred.p_max - model->pred.p_min > VALUE_EPS)) {
        fprintf(stderr, "empty training value range\n");
        return false;
    }

    model->motif_cfg.peak_thr   = viscum_quantile(values, n_val, prm->peak_quantile);
    model->motif_cfg.max_dur    = prm->max_dur;
    model->motif_cfg.refractory = PEAK_REFRACTORY;

    /* --- Detect the motifs, compute the observation residuals --- */
    uint32_t n = 0u;
    uint32_t n_resid = 0u;
    if (!detect_motifs(tr, n_train, &model->motif_cfg, resid, &n, &n_resid)) {
        return false;
    }

    /* Fixed-windows ablation: detect again, no peak, cut at the mean motif duration */
    if (prm->ablation == ABLATION_FIXED_WINDOWS && n > 0u) {
        double dur = 0.0;
        for (uint32_t k = 0u; k < n; k++) {
            dur += motif_storage[k].duration;
        }
        model->motif_cfg.peak_thr = INFINITY;
        model->motif_cfg.max_dur  = (float)(dur / (double)n);

        if (!detect_motifs(tr, n_train, &model->motif_cfg, resid, &n, &n_resid)) {
            return false;
        }
    }

    /* Learn the residuals distribution */
    if (n == 0u || !viscum_train_residuals(&model->pred, resid, n_resid)) {
        fprintf(stderr, "no training motif\n");
        return false;
    }

    /* --- Fit the regimes, label the motifs, learn the n-grams --- */
    if (viscum_train_regimes(&model->regimes, motif_storage, n, prm->n_regimes, prm->n_exemplars, DURATION_WEIGHT, prm->medoids, labels, feat, order, medoid_work) == 0u) {
        fprintf(stderr, "regimes fitting failed\n");
        return false;
    }

    /* Count the label n-grams (label 0 breaks the history at each block), compact on request */
    uint32_t n_seq = 0u;
    for (uint32_t k = 0u; k < n; k++) {
        if (block_first[k] && k > 0u) {
            label_seq[n_seq++] = 0u;
        }
        label_seq[n_seq++] = labels[k];
    }
    (void)viscum_train_ngrams(&model->pred, label_seq, n_seq, ngram_work, NGRAM_WORK_CAPACITY);
    if (prm->ngram_compact && !viscum_train_compact_ngrams(&model->pred, model->regimes.n_regimes, ngram_compact, (uint32_t)sizeof(ngram_compact))) {
        fprintf(stderr, "n-gram table not compacted (labels, order or storage)\n");
    }

    res->motifs   = motif_storage;
    res->starts   = starts;
    res->labels   = labels;
    res->n_motifs = n;

    return true;
}

bool train_model(const trace_t *tr, uint32_t n_train, const train_params_t *prm, viscum_model_t *model, train_result_t *res)
{
    /* --- Configure the predictor (ablations applied) --- */
    (void)memset(model, 0, sizeof(*model));
    viscum_pred_cfg_t cfg = {
        .hist_order    = (uint8_t)prm->hist_order,
        .n_samples     = prm->n_samples,
        .ngram_min_obs = (prm->ablation == ABLATION_NO_NGRAM) ? UINT32_MAX : prm->ngram_min_obs,
        .sigma         = (prm->ablation == ABLATION_NO_PREFIX) ? INFINITY : prm->sigma,
        .offset_tau    = (prm->ablation == ABLATION_NO_REVERSION) ? 0.0f : prm->offset_tau,
    };

    bool valid = n_train >= 2u && prm->n_regimes > 0u && prm->n_regimes <= VISCUM_MAX_REGIMES && prm->hist_order <= VISCUM_NGRAM_MAX_ORDER;
    if (!valid || !viscum_pred_init(&model->pred, &cfg, ngram_storage, NGRAM_CAPACITY)) {
        fprintf(stderr, "training init failed\n");
        return false;
    }

    /* --- Work buffers (residuals: every sample, plus each shared motif boundary) --- */
    float *values = malloc((size_t)n_train * sizeof(*values));  /* sorted training values */
    float *resid  = malloc(((size_t)n_train + TRAIN_MOTIF_CAPACITY) * sizeof(*resid));

    bool ok = false;
    if (values == NULL || resid == NULL) {
        fprintf(stderr, "out of memory\n");
    } else {
        ok = train_steps(tr, n_train, prm, model, res, values, resid);
    }

    free(values);
    free(resid);
    return ok;
}
