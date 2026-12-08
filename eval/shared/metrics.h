/* ============================================================
 * metrics.h - Scoring of predicted intervals (host and device)
 *
 * Every method predicts the EVAL_LEVELS quantiles of EVAL_QUANTILES (N_INTERVALS central intervals and the median).
 * Metrics of the value:
 *  - cover: share of truths outside the widest (95 %) interval (5 % if reliable),
 *  - sharpness: width of the widest interval,
 *  - pinball loss (PL): mean over the levels.
 * Sharpness and PL are divided by the training dynamic range.
 * ============================================================ */

#ifndef METRICS_H
#define METRICS_H

#include <stdint.h>

#include "config_shared.h"

/* Central intervals [lo, hi], widest first, and median (n = 0: no prediction). */
typedef struct {
    float    lo[N_INTERVALS];
    float    hi[N_INTERVALS];
    float    median;
    uint32_t n;
} intervals_t;

/* EVAL_QUANTILES as an array (also the levels of the baseline error quantiles). */
extern const float EVAL_LEVEL_VALUES[EVAL_LEVELS];

/* Return the name of method m (METHOD_MODEL, then 1 + baseline id). */
const char *method_name(uint32_t m);

/* Metrics of one horizon, summed over its n_eval predictions. */
typedef struct {
    uint32_t n_eval;
    uint32_t missed;                /* truths outside the widest interval (95 %) */
    float    sharpness;
    float    pl;
} eval_metrics_t;

/* Build iv from q[EVAL_LEVELS]; empty if q is NULL. */
void  intervals_from_quantiles(intervals_t *iv, const float *q);

/* Add the score of iv against p_true to m, normalised by p_range (metric_range); return its normalised PL. */
float metric_score(eval_metrics_t *m, const intervals_t *iv, float p_true, float p_range);

/* Mean metrics of one method at one horizon (cover, sharp in %). */
typedef struct {
    float cover;
    float sharp;
    float pl;
} mean_metrics_t;

/* Return the mean metrics of m. */
mean_metrics_t metric_means(const eval_metrics_t *m);

/* Return the skill (%) of a lower-is-better score vs the reference (persistence): positive when better, 0 without reference. */
float metric_skill(float score, float ref);

/* Return the metrics scale: training range p_max - p_min (at least VALUE_EPS). */
float metric_range(float p_min, float p_max);

#endif /* METRICS_H */
