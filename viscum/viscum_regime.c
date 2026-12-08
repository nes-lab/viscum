/* ============================================================
 * viscum_regime.c - On-device regime queries
 * ============================================================ */

#include <math.h>

#include "viscum_regime.h"

void viscum_regime_features(const viscum_regime_set_t *rs, const viscum_motif_t *m, float *feat)
{
    float shape_scale = rs->inv_std_shape / sqrtf((float)VISCUM_MOTIF_POINTS);

    /* Feature 0: duration */
    feat[0] = rs->w_dur * (m->duration - rs->mean_dur) * rs->inv_std_dur;

    /* Features 1..: shape relative to its start value */
    for (uint32_t k = 0u; k < VISCUM_MOTIF_POINTS; k++) {
        feat[1u + k] = ((m->shape[k] - m->shape[0]) - rs->mean_shape) * shape_scale;
    }
}

float viscum_regime_dist2(const float *a, const float *b)
{
    float d = 0.0f;
    for (uint32_t k = 0u; k < VISCUM_FEAT_DIM; k++) {
        float x = a[k] - b[k];
        d += x * x;
    }
    return d;
}

void viscum_regime_exemplar(const viscum_regime_set_t *rs, uint32_t j, viscum_motif_t *m)
{
    m->duration = viscum_regime_duration(rs, j);
    for (uint32_t k = 0u; k < VISCUM_MOTIF_POINTS; k++) {
        m->shape[k] = viscum_regime_point(rs, j, k);
    }
}

uint8_t viscum_regime_predict(const viscum_regime_set_t *rs, const viscum_motif_t *m)
{
    float feat[VISCUM_FEAT_DIM];
    viscum_regime_features(rs, m, feat);

    float best_d = INFINITY;
    uint8_t best = 0u;
    for (uint32_t c = 0u; c < rs->n_regimes; c++) {
        float d = viscum_regime_dist2(feat, rs->regimes[c].centroid);
        if (d < best_d) {
            best_d = d;
            best   = (uint8_t)(c + 1u);
        }
    }
    return best;
}
