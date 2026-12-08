/* ============================================================
 * viscum_regime.h - Regimes of the motifs (on-device queries)
 *
 * A regime = a cluster of motifs fitted offline: a centroid in the normalised feature space, a few exemplars drawn by the prediction, and the mean value of its training motifs (which the paths may converge to).
 *
 * Shapes are relative (minus the motif start value): regimes cluster form, not level; the predicted paths carry the level.
 *
 * Features (VISCUM_FEAT_DIM): duration z-scored times w_dur, then the relative shape z-scored (pooled) and divided by sqrt(VISCUM_MOTIF_POINTS) so the shape weighs as one dimension.
 *
 * Exemplars: quantised on 8 bits (steps shared by the set), with precomputed areas (a path only decodes the motifs a horizon falls in), weighted by the training motifs they stand for.
 * ============================================================ */

#ifndef VISCUM_REGIME_H
#define VISCUM_REGIME_H

#include <stdint.h>

#include "viscum_config.h"
#include "viscum_motif.h"

/* Quantised exemplar: duration * dur_step, shape_lo + shape[k] * shape_step. */
typedef struct {
    uint8_t duration;                       /* >= 1 */
    uint8_t weight;                         /* >= 1, relative within the regime */
    uint8_t shape[VISCUM_MOTIF_POINTS];
} viscum_exemplar_t;

/* Regime c (label c + 1, 0 = none). */
typedef struct {
    uint16_t ex_first;                      /* exemplars of the regime  */
    uint16_t ex_count;
    uint16_t ex_weight;                     /* sum of their weights     */
    float    centroid[VISCUM_FEAT_DIM];     /* normalised features      */
    float    mean;                          /* mean value of its training motifs */
} viscum_regime_t;

/* Regimes of a fit and their shared normalisation. */
typedef struct {
    uint32_t          n_regimes;
    viscum_regime_t   regimes[VISCUM_MAX_REGIMES];
    float             mean_dur, inv_std_dur, w_dur;
    float             mean_shape, inv_std_shape;
    float             dur_step, shape_lo, shape_step;  /* exemplar quantisation */
    uint32_t          n_exemplars;
    viscum_exemplar_t exemplars[VISCUM_MAX_EXEMPLARS];
    float             areas[VISCUM_MAX_EXEMPLARS];     /* integral of each decoded exemplar */
} viscum_regime_set_t;

/* On-device memory of the regimes, counting only the used regimes and exemplars (the device is built with VISCUM_MAX_EXEMPLARS = n_exemplars). */
static inline uint32_t viscum_regime_memory(const viscum_regime_set_t *rs)
{
    return (uint32_t)(sizeof(*rs) - sizeof(rs->regimes) - sizeof(rs->exemplars) - sizeof(rs->areas) + rs->n_regimes * sizeof(rs->regimes[0]) + rs->n_exemplars * (sizeof(rs->exemplars[0]) + sizeof(rs->areas[0])));
}

/* Normalised features feat[VISCUM_FEAT_DIM] of a detected (absolute) motif m. */
void    viscum_regime_features(const viscum_regime_set_t *rs, const viscum_motif_t *m, float *feat);

/* Squared Euclidean distance of two feature vectors. */
float   viscum_regime_dist2(const float *a, const float *b);

/* Decode exemplar j (j < n_exemplars) into m (relative shape). */
void    viscum_regime_exemplar(const viscum_regime_set_t *rs, uint32_t j, viscum_motif_t *m);

/* Duration of exemplar j (s). */
static inline float viscum_regime_duration(const viscum_regime_set_t *rs, uint32_t j)
{
    return (float)rs->exemplars[j].duration * rs->dur_step;
}

/* Shape point k of exemplar j (relative). */
static inline float viscum_regime_point(const viscum_regime_set_t *rs, uint32_t j, uint32_t k)
{
    return rs->shape_lo + (float)rs->exemplars[j].shape[k] * rs->shape_step;
}

/* Label (index + 1) of the nearest regime, 0 if none. */
uint8_t viscum_regime_predict(const viscum_regime_set_t *rs, const viscum_motif_t *m);

#endif /* VISCUM_REGIME_H */
