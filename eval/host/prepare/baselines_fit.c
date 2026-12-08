/* ============================================================
 * baselines_fit.c - Fitting of the baselines (host only)
 * ============================================================ */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "config_prepare.h"
#include "baselines_fit.h"
#include "metrics.h"
#include "viscum_prediction.h"      /* viscum_sort, viscum_quantile */

/* Error quantiles of x (sorted in place) at EVAL_LEVELS, minus the median:
 * the predicted median stays the point forecast. */
static void fill_quantiles(float *x, uint32_t n, float *q)
{
    viscum_sort(x, n);
    float median = viscum_quantile(x, n, 0.5f);
    for (uint32_t k = 0u; k < EVAL_LEVELS; k++) {
        q[k] = viscum_quantile(x, n, EVAL_LEVEL_VALUES[k]) - median;
    }
}

uint32_t baselines_fit_stride(uint32_t n_train)
{
    uint32_t stride = (n_train + BASE_MAX_FIT - 1u) / BASE_MAX_FIT;
    return (stride < BASE_FIT_STRIDE) ? BASE_FIT_STRIDE : stride;
}

/* Fitted samples (every stride) with their truth at every horizon (NAN beyond the end of their part: fit or calibration). */
typedef struct {
    uint32_t stride;
    uint32_t n;
    float   *value;                         /* [k * n_horizons + h] */
    float   *acc;
} fit_set_t;

/* Build the fitted samples; false out of memory. */
static bool fit_set_build(fit_set_t *fs, const trace_t *tr, uint32_t n_fit, uint32_t n_train, const float *horizons, uint32_t n_horizons)
{
    fs->stride = baselines_fit_stride(n_train);
    fs->n = (n_train - 1u) / fs->stride + 1u;  /* samples 0, stride, ... below n_train */
    fs->value = malloc((size_t)fs->n * n_horizons * sizeof(*fs->value));
    fs->acc   = malloc((size_t)fs->n * n_horizons * sizeof(*fs->acc));
    if (fs->value == NULL || fs->acc == NULL) {
        return false;
    }
    for (uint32_t k = 0u; k < fs->n; k++) {
        uint32_t i = k * fs->stride;
        double t_end = tr->t[((i < n_fit) ? n_fit : n_train) - 1u];
        for (uint32_t h = 0u; h < n_horizons; h++) {
            float *v = &fs->value[(size_t)k * n_horizons + h];
            float *a = &fs->acc[(size_t)k * n_horizons + h];
            if (tr->t[i] + (double)horizons[h] > t_end || !trace_truth(tr, i, horizons[h], v, a)) {
                *v = NAN;
                *a = NAN;
            }
        }
    }
    return true;
}

/* Free the fitted samples. */
static void fit_set_free(fit_set_t *fs)
{
    free(fs->value);
    free(fs->acc);
}

/* Fit AR(p) around the training mean: Levinson-Durbin on the biased autocovariances, order of lowest BIC kept (coefficients in phi).
 * Only within-block pairs count, summed then divided by n: a sum of per-block biased autocovariances stays positive definite, so every reflection coefficient stays in (-1, 1).
 * (Averaging each lag over its own pair count would break this and stop the search early.) */
static void fit_ar_order(baselines_t *b, const trace_t *tr, uint32_t n_train, float *phi)
{
    /* --- Biased autocovariances, within the blocks --- */
    double mean = trace_mean(tr, n_train);
    double r[AR_MAX_ORDER + 1u];
    for (uint32_t l = 0u; l <= AR_MAX_ORDER; l++) {
        double s = 0.0;
        for (uint32_t i = 0u; i + l < n_train; i++) {
            if (trace_block_first(tr, i + l) == trace_block_first(tr, i)) {
                s += ((double)tr->p[i] - mean) * ((double)tr->p[i + l] - mean);
            }
        }
        r[l] = s / (double)n_train;
    }

    /* --- Levinson-Durbin, lowest BIC kept --- */
    b->ar_mean  = (float)mean;
    b->ar_order = 0u;
    if (r[0] <= 0.0) {
        return;                             /* constant: the mean */
    }
    double a[AR_MAX_ORDER + 1u] = {0.0}, prev[AR_MAX_ORDER + 1u];
    double err = r[0];
    double best_bic = (double)n_train * log(err);
    for (uint32_t m = 1u; m <= AR_MAX_ORDER; m++) {
        /* Reflection coefficient k, then a[1..m] and the error */
        double k = r[m];
        for (uint32_t i = 1u; i < m; i++) {
            k -= a[i] * r[m - i];
        }
        k /= err;
        (void)memcpy(prev, a, sizeof(a));
        a[m] = k;
        for (uint32_t i = 1u; i < m; i++) {
            a[i] = prev[i] - k * prev[m - i];
        }
        err *= 1.0 - k * k;
        if (err <= 0.0) {
            fprintf(stderr, "baselines: AR search stopped at order %u (reflection coefficient %g, numerically singular)\n", m, k);
            break;
        }

        double bic = (double)n_train * log(err) + (double)m * log((double)n_train);
        if (bic < best_bic) {
            best_bic = bic;
            b->ar_order = m;
            for (uint32_t i = 0u; i < m; i++) {
                phi[i] = (float)a[i + 1u];
            }
        }
    }
}

/* AR forecast coefficients at horizon index h, on the last deviations:
 * iterated forecast c_s interpolated at the horizon, and its trapezoid integral. */
static void fit_ar_horizon(baselines_t *b, const float *phi, uint32_t h, float horizon)
{
    const uint32_t p = b->ar_order;
    if (p == 0u) {
        return;
    }
    double k = (double)horizon / (double)b->period;  /* horizon in steps: K + u */
    uint32_t K = (uint32_t)k;
    double u = k - (double)K;

    /* --- Initialise the window: win[s mod p] = c_s, starting with c_{-r} = e_r --- */
    double win[AR_MAX_ORDER][AR_MAX_ORDER];
    (void)memset(win, 0, sizeof(win));
    for (uint32_t r = 0u; r < p; r++) {
        win[(p - r) % p][r] = 1.0;
    }
    /* --- Iterate up to step K + 1, integrate up to step K (trapezoids) --- */
    double acc[AR_MAX_ORDER] = {0.0}, c_k[AR_MAX_ORDER], next[AR_MAX_ORDER];
    for (uint32_t s = 1u; s <= K + 1u; s++) {
        /* c_s = sum_i phi_i c_{s-i} */
        for (uint32_t j = 0u; j < p; j++) {
            next[j] = 0.0;
            for (uint32_t i = 1u; i <= p; i++) {
                next[j] += (double)phi[i - 1u] * win[(s + p - i) % p][j];
            }
        }
        const double *prev = win[(s - 1u) % p];
        if (s <= K) {
            for (uint32_t j = 0u; j < p; j++) {
                acc[j] += 0.5 * (prev[j] + next[j]);
            }
        } else {
            (void)memcpy(c_k, prev, sizeof(c_k));  /* s = K + 1: keep c_K */
        }
        (void)memcpy(win[s % p], next, sizeof(next));
    }
    /* --- Interpolate c_K..c_{K+1}, add the partial step integral --- */
    for (uint32_t j = 0u; j < p; j++) {
        b->ar_value[h][j] = (float)((1.0 - u) * c_k[j] + u * next[j]);
        b->ar_acc[h][j]   = (float)((double)b->period * (acc[j] + u * ((1.0 - 0.5 * u) * c_k[j] + 0.5 * u * next[j])));
    }
}

/* EWMA: pick the EWMA_TAU_VALUES time constant of lowest value MAE over the horizons, in one replay of [0, n_fit) (cold at each block, errors once warm). */
static void fit_ewma(baselines_t *b, const trace_t *tr, uint32_t n_fit, const fit_set_t *fs)
{
    static const float TAU[N_EWMA_TAU] = EWMA_TAU_VALUES;
    const uint32_t nh = b->n_horizons;
    float alpha[N_EWMA_TAU], level[N_EWMA_TAU];
    double err[N_EWMA_TAU] = {0.0};
    for (uint32_t c = 0u; c < N_EWMA_TAU; c++) {
        alpha[c] = 1.0f - expf(-b->period / TAU[c]);
    }

    /* --- Replay, sum the errors of every tau at the fitted samples --- */
    for (uint32_t i = 0u; i < n_fit; i++) {
        bool cold = trace_block_first(tr, i) == i;
        for (uint32_t c = 0u; c < N_EWMA_TAU; c++) {
            level[c] = cold ? tr->p[i] : level[c] + alpha[c] * (tr->p[i] - level[c]);
        }
        if (i % fs->stride != 0u || !trace_block_warm(tr, i)) {
            continue;
        }
        const float *truth = &fs->value[(size_t)(i / fs->stride) * nh];
        for (uint32_t h = 0u; h < nh; h++) {
            for (uint32_t c = 0u; c < N_EWMA_TAU && !isnan(truth[h]); c++) {
                err[c] += fabs((double)truth[h] - (double)level[c]);
            }
        }
    }

    uint32_t best = 0u;
    for (uint32_t c = 1u; c < N_EWMA_TAU; c++) {
        if (err[c] < err[best]) {
            best = c;
        }
    }
    b->ewma_tau   = TAU[best];
    b->ewma_alpha = alpha[best];
}

/* Error slot of quantity q (0 value, 1 accumulated), baseline id, horizon h. */
static float *err_buf(float *buf, uint32_t q, uint32_t id, uint32_t h, uint32_t nh, size_t cap)
{
    return buf + (((size_t)q * N_SPREAD_BASELINES + id) * nh + h) * cap;  /* buf[q][id][h][cap] */
}

/* Fit the error quantiles of every baseline (not the MLP: direct quantiles) on [n_fit, n_train), replaying the training part as in the evaluation (cold at each block, errors once warm).
 * False out of memory or on a horizon without calibration sample. */
static bool fit_spread(baselines_t *b, const trace_t *tr, uint32_t n_fit, uint32_t n_train, const float *horizons, const fit_set_t *fs)
{
    const uint32_t nh = b->n_horizons;
    const size_t cap = fs->n;
    float *buf = malloc(2u * N_SPREAD_BASELINES * nh * cap * sizeof(*buf));
    uint32_t *cnt = calloc(nh, sizeof(*cnt));
    if (buf == NULL || cnt == NULL) {
        free(buf);
        free(cnt);
        return false;
    }

    /* --- Replay, collect the errors at the calibration samples --- */
    baseline_context_t ctx;
    for (uint32_t i = 0u; i < n_train; i++) {
        if (trace_block_first(tr, i) == i) {
            baseline_context_fresh(&ctx, tr->p[i]);
        }
        baseline_context_update(&ctx, b, tr->p[i]);
        if (i < n_fit || i % fs->stride != 0u || !trace_block_warm(tr, i)) {
            continue;
        }
        uint32_t k = i / fs->stride;
        for (uint32_t h = 0u; h < nh; h++) {
            float p_true = fs->value[(size_t)k * nh + h];
            float acc_true = fs->acc[(size_t)k * nh + h];
            if (isnan(p_true)) {
                continue;
            }
            for (uint32_t id = 0u; id < N_SPREAD_BASELINES; id++) {
                float v, a;
                baseline_point(b, &ctx, (baseline_id_t)id, h, horizons[h], &v, &a);
                err_buf(buf, 0u, id, h, nh, cap)[cnt[h]] = p_true - v;
                err_buf(buf, 1u, id, h, nh, cap)[cnt[h]] = acc_true - a;
            }
            cnt[h]++;
        }
    }

    bool ok = true;
    for (uint32_t h = 0u; h < nh && ok; h++) {
        if (cnt[h] == 0u) {
            fprintf(stderr, "baselines: no calibration sample at horizon %g s\n", (double)horizons[h]);
            ok = false;
            break;
        }
        for (uint32_t id = 0u; id < N_SPREAD_BASELINES; id++) {
            fill_quantiles(err_buf(buf, 0u, id, h, nh, cap), cnt[h], b->spread[id].q_value[h]);
            fill_quantiles(err_buf(buf, 1u, id, h, nh, cap), cnt[h], b->spread[id].q_acc[h]);
        }
    }
    free(buf);
    free(cnt);
    return ok;
}

bool baselines_fit(baselines_t *b, const trace_t *tr, uint32_t n_train, const float *horizons, uint32_t n_horizons, const baseline_nn_t *nn)
{
    /* --- Check the arguments --- */
    (void)memset(b, 0, sizeof(*b));
    uint32_t n_fit = n_train - (uint32_t)(BASE_CALIB_FRAC * (float)n_train);  /* fit part, then calibration part */
    if (n_train < BASE_MIN_FIT * BASE_FIT_STRIDE || n_fit < AR_MIN_TRAIN_PER_ORDER * AR_MAX_ORDER || n_horizons == 0u || n_horizons > BASE_MAX_HORIZONS || nn == NULL) {
        fprintf(stderr, "baselines: too short training part, no MLP or not 1 to %u horizons\n", BASE_MAX_HORIZONS);
        return false;
    }

    b->period     = (float)trace_period(tr);
    b->n_horizons = n_horizons;
    float h_max = 0.0f;
    for (uint32_t h = 0u; h < n_horizons; h++) {
        h_max = fmaxf(h_max, horizons[h]);
    }
    if (h_max > nn->h_max) {
        fprintf(stderr, "baselines: horizon %g s beyond the MLP (NN_H_MAX = %g s)\n", (double)h_max, (double)nn->h_max);
        return false;
    }
    b->nn = nn;

    /* --- Fit AR(p) --- */
    float phi[AR_MAX_ORDER];
    fit_ar_order(b, tr, n_fit, phi);
    for (uint32_t h = 0u; h < n_horizons; h++) {
        fit_ar_horizon(b, phi, h, horizons[h]);
    }

    /* --- Fit the EWMA time constant, then the error quantiles --- */
    fit_set_t fs;
    bool ok = fit_set_build(&fs, tr, n_fit, n_train, horizons, n_horizons);
    if (ok) {
        fit_ewma(b, tr, n_fit, &fs);
        ok = fit_spread(b, tr, n_fit, n_train, horizons, &fs);
    }
    if (!ok) {
        fprintf(stderr, "baselines: fitting failed (memory)\n");
    }
    fit_set_free(&fs);
    return ok;
}

