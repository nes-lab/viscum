/* ============================================================
 * metrics.c - Scoring of a predicted set of intervals (host and device)
 * ============================================================ */

#include <stddef.h>
#include <math.h>

#include "metrics.h"
#include "baselines.h"

const float EVAL_LEVEL_VALUES[EVAL_LEVELS] = EVAL_QUANTILES;

_Static_assert(COUNT_OF(EVAL_QUANTILES) == EVAL_LEVELS, "EVAL_QUANTILES: 2 * N_INTERVALS + 1 levels (config_shared.h)");

void intervals_from_quantiles(intervals_t *iv, const float *q)
{
    iv->n = (q != NULL) ? N_INTERVALS : 0u;
    if (q == NULL) {
        return;
    }
    for (uint32_t k = 0u; k < N_INTERVALS; k++) {
        iv->lo[k] = q[k];
        iv->hi[k] = q[EVAL_LEVELS - 1u - k];
    }
    iv->median = q[N_INTERVALS];
}

/* Pinball loss of quantile q at level tau vs y: tau (y - q) above q, (1 - tau) (q - y) below. */
static float pinball(float q, float tau, float y)
{
    float u = y - q;
    return (u >= 0.0f) ? tau * u : (tau - 1.0f) * u;
}

/* Mean pinball loss of the bounds and median of iv vs y. */
static float intervals_pinball(const intervals_t *iv, float y)
{
    float sum = pinball(iv->median, EVAL_LEVEL_VALUES[N_INTERVALS], y);
    for (uint32_t k = 0u; k < N_INTERVALS; k++) {
        sum += pinball(iv->lo[k], EVAL_LEVEL_VALUES[k], y);
        sum += pinball(iv->hi[k], EVAL_LEVEL_VALUES[EVAL_LEVELS - 1u - k], y);
    }
    return sum / (float)EVAL_LEVELS;
}

float metric_score(eval_metrics_t *m, const intervals_t *iv, float p_true, float p_range)
{
    m->n_eval++;

    /* Cover: truth outside the widest interval */
    if (p_true < iv->lo[0] || p_true > iv->hi[0]) {
        m->missed++;
    }

    /* Sharpness: width of the widest interval */
    m->sharpness += (iv->hi[0] - iv->lo[0]) / p_range;

    /* Mean pinball loss */
    float pl = intervals_pinball(iv, p_true) / p_range;
    m->pl += pl;
    return pl;
}

mean_metrics_t metric_means(const eval_metrics_t *m)
{
    mean_metrics_t mm;
    float inv = (m->n_eval > 0u) ? 1.0f / (float)m->n_eval : 0.0f;
    mm.cover     = 100.0f * (float)m->missed * inv;
    mm.sharp     = 100.0f * m->sharpness * inv;
    mm.pl        = m->pl * inv;
    return mm;
}

float metric_skill(float score, float ref)
{
    return (ref > 0.0f) ? 100.0f * (1.0f - score / ref) : 0.0f;
}

float metric_range(float p_min, float p_max)
{
    return fmaxf(p_max - p_min, VALUE_EPS);
}

const char *method_name(uint32_t m)
{
    return (m == METHOD_MODEL) ? "model" : baseline_name((baseline_id_t)(m - 1u));
}
