/* ============================================================
 * nn_fit.c - Training of the MLP baseline (host only)
 * ============================================================ */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "config_prepare.h"
#include "nn_fit.h"
#include "baselines_fit.h"          /* baselines_fit_stride */
#include "metrics.h"                /* EVAL_LEVEL_VALUES */
#include "viscum_prediction.h"      /* rng, sort, quantile */

#if NN_FIT_HORIZONS == 0
#error "NN_FIT_HORIZONS must be positive (config_prepare.h)"
#endif

_Static_assert(N_NN_HIDDEN > 0u, "NN_HIDDEN_VALUES: at least one width (config_prepare.h)");

static const uint32_t HIDDEN_GRID[N_NN_HIDDEN] = NN_HIDDEN_VALUES;

/* Samples: features and normalised targets (value, mean value) per horizon, NAN if unknown.
 * [0, n_fit) train, [n_fit, n) validate. */
typedef struct {
    uint32_t n;
    uint32_t n_fit;
    float   *x;                             /* [k * NN_FEATURES + f] */
    float   *y;                             /* [(k * NN_FIT_HORIZONS + j) * 2 + quantity] */
} nn_set_t;

/* Hidden width and layer offsets in the packed weights (as baselines.c). */
typedef struct {
    uint32_t hd;
    uint32_t n_w;
    uint32_t w1, b1, w2, b2, w3, b3;
} nn_shape_t;

/* Work of one sample: activations, outputs, quantiles, gradients. */
typedef struct {
    double x[NN_INPUTS];
    double a1[NN_MAX_HIDDEN], a2[NN_MAX_HIDDEN];
    double z[NN_OUTPUTS], q[NN_OUTPUTS];
    double dz[NN_OUTPUTS], d2[NN_MAX_HIDDEN], d1[NN_MAX_HIDDEN];
} nn_work_t;

/* Training horizon j (s). */
static float fit_horizon(uint32_t j)
{
    return NN_H_MAX * (float)(j + 1u) / (float)NN_FIT_HORIZONS;
}

/* Target of quantity qt (0 value, 1 mean value), sample k, horizon j. */
static float *target(const nn_set_t *s, uint32_t k, uint32_t j, uint32_t qt)
{
    return &s->y[((size_t)k * NN_FIT_HORIZONS + j) * 2u + qt];
}

/* ---------------- Samples ---------------- */

/* Set the sizes and normalisation of nn from the training part. */
static void nn_setup(baseline_nn_t *nn, const trace_t *tr, uint32_t n_train)
{
    float period = (float)trace_period(tr);
    float p_min, p_max;
    trace_range(tr, n_train, &p_min, &p_max);
    nn->p_min   = p_min;
    nn->p_range = fmaxf(p_max - p_min, VALUE_EPS);
    nn->h_max   = NN_H_MAX;
    nn->block_samples = (uint32_t)ceilf(NN_WINDOW / period / (float)NN_BLOCKS);
    nn->block_samples = (nn->block_samples < 1u) ? 1u : nn->block_samples;
}

/* Sample i is kept: every stride, once its block's input window is full. */
static bool nn_kept(const trace_t *tr, uint32_t i, uint32_t stride, uint32_t window)
{
    return i % stride == 0u && i - trace_block_first(tr, i) >= window;
}

/* Build the samples by replaying the training part (cold at each block).
 * False on too few samples or out of memory. */
static bool nn_set_build(nn_set_t *s, const baseline_nn_t *nn, const trace_t *tr, uint32_t n_train)
{
    /* --- Count the kept samples --- */
    const uint32_t stride = baselines_fit_stride(n_train);
    const uint32_t window = NN_BLOCKS * nn->block_samples - 1u;  /* samples before the last of a full window */
    s->n = 0u;
    for (uint32_t i = 0u; i < n_train; i++) {
        s->n += nn_kept(tr, i, stride, window) ? 1u : 0u;
    }
    s->n_fit = (uint32_t)((float)s->n * (1.0f - NN_VALID_FRAC));
    if (s->n_fit < NN_BATCH || s->n_fit >= s->n) {
        return false;
    }
    s->x = malloc((size_t)s->n * NN_FEATURES * sizeof(*s->x));
    s->y = malloc((size_t)s->n * NN_FIT_HORIZONS * 2u * sizeof(*s->y));
    if (s->x == NULL || s->y == NULL) {
        return false;
    }

    /* --- Time of the first validation sample --- */
    double t_valid = tr->t[n_train - 1u];
    for (uint32_t i = 0u, k = 0u; i < n_train; i++) {
        if (nn_kept(tr, i, stride, window) && k++ == s->n_fit) {
            t_valid = tr->t[i];                 /* training targets stop here */
            break;
        }
    }

    /* --- Replay: features and targets of every kept sample --- */
    baseline_context_t ctx;
    for (uint32_t i = 0u, k = 0u; i < n_train && k < s->n; i++) {
        if (trace_block_first(tr, i) == i) {
            baseline_context_fresh(&ctx, tr->p[i]);
        }
        ctx.p = tr->p[i];
        baseline_nn_step(&ctx, nn, tr->p[i]);
        if (!nn_kept(tr, i, stride, window)) {
            continue;
        }
        float x[NN_INPUTS];
        baseline_nn_inputs(nn, &ctx, 0.0f, x);
        (void)memcpy(&s->x[(size_t)k * NN_FEATURES], x, NN_FEATURES * sizeof(x[0]));
        double t_end = (k < s->n_fit) ? t_valid : tr->t[n_train - 1u];
        for (uint32_t j = 0u; j < NN_FIT_HORIZONS; j++) {
            float h = fit_horizon(j), v, a;
            bool ok = tr->t[i] + (double)h <= t_end && trace_truth(tr, i, h, &v, &a);
            *target(s, k, j, 0u) = ok ? (v - nn->p_min) / nn->p_range : NAN;
            *target(s, k, j, 1u) = ok ? (a / h - nn->p_min) / nn->p_range : NAN;
        }
        k++;
    }
    return true;
}

/* Free the samples. */
static void nn_set_free(nn_set_t *s)
{
    free(s->x);
    free(s->y);
}

/* Horizon j of sample k if known, else the longest shorter known one; NN_FIT_HORIZONS if none. */
static uint32_t known_horizon(const nn_set_t *s, uint32_t k, uint32_t j)
{
    for (uint32_t m = j + 1u; m > 0u; m--) {
        if (!isnan(*target(s, k, m - 1u, 0u))) {
            return m - 1u;
        }
    }
    return NN_FIT_HORIZONS;
}

/* ---------------- Network (double precision) ---------------- */

/* Set the layer offsets of a network of hd hidden units. */
static void nn_shape(nn_shape_t *sh, uint32_t hd)
{
    sh->hd  = hd;
    sh->w1  = 0u;
    sh->b1  = sh->w1 + hd * NN_INPUTS;
    sh->w2  = sh->b1 + hd;
    sh->b2  = sh->w2 + hd * hd;
    sh->w3  = sh->b2 + hd;
    sh->b3  = sh->w3 + NN_OUTPUTS * hd;
    sh->n_w = sh->b3 + NN_OUTPUTS;
}

/* log(1 + e^z) and its inverse. */
static double softplus(double z)
{
    return (z > NN_FIT_SOFTPLUS_LINEAR) ? z : log1p(exp(z));
}

static double softplus_inv(double y)
{
    return (y > NN_FIT_SOFTPLUS_LINEAR) ? y : log(expm1(y));
}

/* Dense layer w ([rows][cols] then rows biases) on in, tanh if act; return the next layer's weights (as baselines.c, in double). */
static const double *dense(const double *w, const double *in, uint32_t rows, uint32_t cols, bool act, double *out)
{
    const double *bias = w + rows * cols;
    for (uint32_t r = 0u; r < rows; r++) {
        double s = bias[r];
        for (uint32_t c = 0u; c < cols; c++) {
            s += w[r * cols + c] * in[c];
        }
        out[r] = act ? tanh(s) : s;
    }
    return bias + rows;
}

/* Forward pass on wk->x; quantiles in wk->q (as baselines.c). */
static void forward(const nn_shape_t *sh, const double *p, nn_work_t *wk)
{
    const double *w = dense(p + sh->w1, wk->x, sh->hd, NN_INPUTS, true, wk->a1);
    w = dense(w, wk->a1, sh->hd, sh->hd, true, wk->a2);
    (void)dense(w, wk->a2, NN_OUTPUTS, sh->hd, false, wk->z);
    for (uint32_t half = 0u; half < NN_OUTPUTS; half += EVAL_LEVELS) {
        wk->q[half] = wk->z[half];
        for (uint32_t k = 1u; k < EVAL_LEVELS; k++) {
            wk->q[half + k] = wk->q[half + k - 1u] + softplus(wk->z[half + k]);
        }
    }
}

/* Mean pinball loss of wk->q against y[2]; if grad, its gradient in wk->dz. */
static double pinball(nn_work_t *wk, const float *y, bool grad)
{
    double loss = 0.0;
    for (uint32_t half = 0u; half < 2u; half++) {
        const uint32_t o0 = half * EVAL_LEVELS;
        double gq[EVAL_LEVELS];
        for (uint32_t k = 0u; k < EVAL_LEVELS; k++) {
            double tau = (double)EVAL_LEVEL_VALUES[k], u = (double)y[half] - wk->q[o0 + k];
            loss += (u >= 0.0) ? tau * u : (tau - 1.0) * u;
            gq[k] = (((u < 0.0) ? 1.0 : 0.0) - tau) / (double)NN_OUTPUTS;  /* d loss / d q */
        }
        if (!grad) {
            continue;
        }
        /* Chain through the cumulative softplus: q_k depends on z_0 and on z_1..z_k */
        double suffix = 0.0;
        for (uint32_t k = EVAL_LEVELS; k-- > 0u;) {
            suffix += gq[k];
            wk->dz[o0 + k] = (k == 0u) ? suffix : suffix / (1.0 + exp(-wk->z[o0 + k]));  /* softplus' = sigmoid */
        }
    }
    return loss / (double)NN_OUTPUTS;
}

/* Add one sample's gradient to g (wk after forward and pinball). */
static void backward(const nn_shape_t *sh, const double *p, nn_work_t *wk, double *g)
{
    const uint32_t hd = sh->hd;

    /* --- Output layer --- */
    for (uint32_t c = 0u; c < hd; c++) {
        wk->d2[c] = 0.0;
    }
    for (uint32_t o = 0u; o < NN_OUTPUTS; o++) {
        double d = wk->dz[o];
        g[sh->b3 + o] += d;
        for (uint32_t c = 0u; c < hd; c++) {
            g[sh->w3 + o * hd + c] += d * wk->a2[c];
            wk->d2[c] += p[sh->w3 + o * hd + c] * d;
        }
    }

    /* --- Second hidden layer (tanh' = 1 - a^2) --- */
    for (uint32_t c = 0u; c < hd; c++) {
        wk->d1[c] = 0.0;
    }
    for (uint32_t r = 0u; r < hd; r++) {
        double d = wk->d2[r] * (1.0 - wk->a2[r] * wk->a2[r]);
        g[sh->b2 + r] += d;
        for (uint32_t c = 0u; c < hd; c++) {
            g[sh->w2 + r * hd + c] += d * wk->a1[c];
            wk->d1[c] += p[sh->w2 + r * hd + c] * d;
        }
    }

    /* --- First hidden layer --- */
    for (uint32_t r = 0u; r < hd; r++) {
        double d = wk->d1[r] * (1.0 - wk->a1[r] * wk->a1[r]);
        g[sh->b1 + r] += d;
        for (uint32_t c = 0u; c < NN_INPUTS; c++) {
            g[sh->w1 + r * NN_INPUTS + c] += d * wk->x[c];
        }
    }
}

/* Inputs: features of sample k, then horizon j. */
static void set_inputs(nn_work_t *wk, const nn_set_t *s, uint32_t k, uint32_t j)
{
    for (uint32_t f = 0u; f < NN_FEATURES; f++) {
        wk->x[f] = (double)s->x[(size_t)k * NN_FEATURES + f];
    }
    wk->x[NN_FEATURES] = (double)(fit_horizon(j) / NN_H_MAX);
}

/* Xavier uniform weights, zero hidden biases; output biases at the target quantiles (first, then softplus gaps) so the untrained network predicts the marginal distribution. */
static void nn_init(const nn_shape_t *sh, double *p, const nn_set_t *s, uint32_t *rng)
{
    (void)memset(p, 0, sh->n_w * sizeof(*p));
    const uint32_t layers[3][3] = { {sh->w1, sh->hd, NN_INPUTS}, {sh->w2, sh->hd, sh->hd}, {sh->w3, NN_OUTPUTS, sh->hd} };  /* offset, rows, cols */
    for (uint32_t l = 0u; l < 3u; l++) {
        double lim = sqrt(6.0 / (double)(layers[l][1] + layers[l][2]));
        for (uint32_t i = 0u; i < layers[l][1] * layers[l][2]; i++) {
            p[layers[l][0] + i] = lim * (2.0 * (double)viscum_rng_uniform(rng) - 1.0);
        }
    }

    /* --- Output biases: marginal quantiles of each quantity --- */
    float *buf = malloc((size_t)s->n_fit * NN_FIT_HORIZONS * sizeof(*buf));
    if (buf == NULL) {
        return;                             /* zero biases: slower start only */
    }
    for (uint32_t qt = 0u; qt < 2u; qt++) {
        uint32_t n = 0u;
        for (uint32_t k = 0u; k < s->n_fit; k++) {
            for (uint32_t j = 0u; j < NN_FIT_HORIZONS; j++) {
                float y = *target(s, k, j, qt);
                if (!isnan(y)) {
                    buf[n++] = y;
                }
            }
        }
        if (n == 0u) {
            continue;
        }
        viscum_sort(buf, n);
        double prev = (double)viscum_quantile(buf, n, EVAL_LEVEL_VALUES[0]);
        p[sh->b3 + qt * EVAL_LEVELS] = prev;
        for (uint32_t k = 1u; k < EVAL_LEVELS; k++) {
            double q = (double)viscum_quantile(buf, n, EVAL_LEVEL_VALUES[k]);
            p[sh->b3 + qt * EVAL_LEVELS + k] = softplus_inv(fmax(q - prev, (double)NN_MIN_STEP));
            prev = fmax(q, prev + (double)NN_MIN_STEP);
        }
    }
    free(buf);
}

/* Mean validation loss, each sample at one horizon (cycling over the grid). */
static double valid_loss(const nn_shape_t *sh, const double *p, const nn_set_t *s, nn_work_t *wk)
{
    double sum = 0.0;
    uint32_t n = 0u;
    for (uint32_t k = s->n_fit; k < s->n; k++) {
        uint32_t j = known_horizon(s, k, k % NN_FIT_HORIZONS);
        if (j == NN_FIT_HORIZONS) {
            continue;
        }
        set_inputs(wk, s, k, j);
        forward(sh, p, wk);
        sum += pinball(wk, target(s, k, j, 0u), false);
        n++;
    }
    return (n > 0u) ? sum / (double)n : INFINITY;
}

/* Train width hd, best epoch in best[].
 * Return its validation loss (INFINITY out of memory). */
static double train_width(uint32_t hd, const nn_set_t *s, double *best)
{
    nn_shape_t sh;
    nn_shape(&sh, hd);
    double *p = malloc(4u * (size_t)sh.n_w * sizeof(*p));       /* parameters, gradient, Adam moments */
    uint32_t *order = malloc((size_t)s->n_fit * sizeof(*order));
    static nn_work_t wk;
    if (p == NULL || order == NULL) {
        free(p);
        free(order);
        return INFINITY;
    }
    double *g = p + sh.n_w, *m = g + sh.n_w, *v = m + sh.n_w;
    (void)memset(m, 0, 2u * (size_t)sh.n_w * sizeof(*m));

    uint32_t rng = NN_SEED ^ hd;            /* one stream per width */
    rng = (rng == 0u) ? 1u : rng;
    nn_init(&sh, p, s, &rng);
    double best_loss = valid_loss(&sh, p, s, &wk);
    (void)memcpy(best, p, sh.n_w * sizeof(*p));
    for (uint32_t k = 0u; k < s->n_fit; k++) {
        order[k] = k;
    }

    /* --- Epochs: shuffle, one horizon per sample, Adam per batch, early stop --- */
    uint32_t step = 0u, since = 0u;
    for (uint32_t e = 0u; e < NN_EPOCHS && since < NN_PATIENCE; e++) {
        for (uint32_t k = s->n_fit - 1u; k > 0u; k--) {  /* Fisher-Yates */
            uint32_t r = viscum_rng_next(&rng) % (k + 1u);
            uint32_t tmp = order[k];
            order[k] = order[r];
            order[r] = tmp;
        }
        for (uint32_t b0 = 0u; b0 < s->n_fit; b0 += NN_BATCH) {
            uint32_t b1 = (b0 + NN_BATCH < s->n_fit) ? b0 + NN_BATCH : s->n_fit, n = 0u;
            (void)memset(g, 0, sh.n_w * sizeof(*g));
            for (uint32_t b = b0; b < b1; b++) {
                uint32_t k = order[b];
                uint32_t j = known_horizon(s, k, viscum_rng_next(&rng) % NN_FIT_HORIZONS);
                if (j == NN_FIT_HORIZONS) {
                    continue;
                }
                set_inputs(&wk, s, k, j);
                forward(&sh, p, &wk);
                (void)pinball(&wk, target(s, k, j, 0u), true);
                backward(&sh, p, &wk, g);
                n++;
            }
            if (n == 0u) {
                continue;
            }

            /* Adam, bias-corrected moments */
            step++;
            double c1 = 1.0 - pow(NN_BETA1, (double)step), c2 = 1.0 - pow(NN_BETA2, (double)step);
            for (uint32_t i = 0u; i < sh.n_w; i++) {
                double gi = g[i] / (double)n;
                m[i] = NN_BETA1 * m[i] + (1.0 - NN_BETA1) * gi;
                v[i] = NN_BETA2 * v[i] + (1.0 - NN_BETA2) * gi * gi;
                p[i] -= NN_LR * (m[i] / c1) / (sqrt(v[i] / c2) + NN_ADAM_EPS);
            }
        }

        double loss = valid_loss(&sh, p, s, &wk);
        if (loss < best_loss) {
            best_loss = loss;
            (void)memcpy(best, p, sh.n_w * sizeof(*p));
            since = 0u;
        } else {
            since++;
        }
    }
    free(p);
    free(order);
    return best_loss;
}

/* ---------------- Training ---------------- */

bool nn_fit(baseline_nn_t *nn, float *w, const trace_t *tr, uint32_t n_train)
{
    for (uint32_t c = 0u; c < N_NN_HIDDEN; c++) {
        if (HIDDEN_GRID[c] < 1u || HIDDEN_GRID[c] > NN_MAX_HIDDEN) {
            fprintf(stderr, "mlp: hidden width %u outside [1, NN_MAX_HIDDEN = %u]\n", HIDDEN_GRID[c], NN_MAX_HIDDEN);
            return false;
        }
    }
    (void)memset(nn, 0, sizeof(*nn));
    nn_setup(nn, tr, n_train);
    nn_set_t s = {0};
    double *best = malloc((size_t)NN_MAX_WEIGHTS * sizeof(*best));
    double *cand = malloc((size_t)NN_MAX_WEIGHTS * sizeof(*cand));
    if (best == NULL || cand == NULL || !nn_set_build(&s, nn, tr, n_train)) {
        fprintf(stderr, "mlp: too short training part or out of memory\n");
        free(best);
        free(cand);
        nn_set_free(&s);
        return false;
    }

    /* --- Train every width, keep the best --- */
    double best_loss = INFINITY;
    for (uint32_t c = 0u; c < N_NN_HIDDEN; c++) {
        uint32_t hd = HIDDEN_GRID[c];
        double loss = train_width(hd, &s, cand);
        if (loss < best_loss) {
            best_loss = loss;
            nn->hidden = hd;
            (void)memcpy(best, cand, NN_WEIGHTS(hd) * sizeof(*best));
        }
    }
    bool ok = isfinite(best_loss);
    if (ok) {
        for (uint32_t i = 0u; i < NN_WEIGHTS(nn->hidden); i++) {
            w[i] = (float)best[i];
        }
        nn->w = w;
    } else {
        fprintf(stderr, "mlp: training failed (memory)\n");
    }
    free(best);
    free(cand);
    nn_set_free(&s);
    return ok;
}
