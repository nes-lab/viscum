/* ============================================================
 * train.h - Offline training pipeline
 *
 * Peak threshold and range, streaming motif detection, observation residuals, regime fitting, n-gram of the label sequence.
 * An ablation overrides the settings.
 * ============================================================ */

#ifndef TRAIN_H
#define TRAIN_H

#include <stdint.h>
#include <stdbool.h>

#include "trace.h"
#include "viscum_runtime.h"

/* Training motifs and labels, kept for the exports. */
typedef struct {
    const viscum_motif_t *motifs;
    const uint32_t       *starts;           /* sample index of every motif start */
    const uint8_t        *labels;
    uint32_t              n_motifs;
} train_result_t;

/* Ablations: one mechanism removed.
 *  - fixed-windows: motifs cut every mean motif duration, no peaks,
 *  - no-ngram: next regime from label frequencies only,
 *  - no-prefix: motif in progress from the prior (infinite sigma),
 *  - no-reversion: no convergence to the mean (offset_tau = 0). */
typedef enum {
    ABLATION_NONE = 0,
    ABLATION_FIXED_WINDOWS,
    ABLATION_NO_NGRAM,
    ABLATION_NO_PREFIX,
    ABLATION_NO_REVERSION,
    N_ABLATIONS
} train_ablation_t;

/* Return the name of ablation a. */
const char *train_ablation_name(train_ablation_t a);

/* Parse an ablation name into *a.
 * False if unknown. */
bool train_ablation_parse(const char *name, train_ablation_t *a);

/* Training settings (defaults: config_prepare.h). */
typedef struct {
    uint32_t n_regimes;             /* <= VISCUM_MAX_REGIMES */
    uint32_t n_exemplars;           /* per regime (VISCUM_MAX_EXEMPLARS in total) */
    bool     medoids;               /* exemplars refined by k-medoids, weighted */
    uint32_t hist_order;            /* n-gram history, <= VISCUM_NGRAM_MAX_ORDER */
    uint32_t n_samples;             /* sampled paths (Sobol points), <= VISCUM_PRED_MAX_SAMPLES */
    uint32_t ngram_min_obs;         /* rarer contexts are skipped by the back-off */
    float    peak_quantile;         /* peak threshold: quantile of the training values */
    float    max_dur;               /* motifs without peak are cut after (s) */
    float    sigma;                 /* prefix likelihood scale (scaled units) */
    float    offset_tau;            /* time constant of the convergence to the mean value (s), 0: none */
    bool     ngram_compact;         /* compact n-gram table (if it fits) */
    train_ablation_t ablation;
} train_params_t;

/* Set the default settings of config_prepare.h. */
void train_params_default(train_params_t *prm);

/* Train the model on the samples [0, n_train) of the trace. */
bool train_model(const trace_t *tr, uint32_t n_train, const train_params_t *prm, viscum_model_t *model, train_result_t *res);

#endif /* TRAIN_H */
