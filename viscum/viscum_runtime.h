/* ============================================================
 * viscum_runtime.h - On-device prediction (full process)
 *
 * The runtime cuts the incoming trace into motifs and predicts from them with a trained model.
 * Typical use:
 *
 *   viscum_runtime_init(&rt, &model, motifs, M, samples, S, seed);
 *   for each sample: viscum_runtime_update(&rt, t, p);
 *   when needed:     viscum_runtime_build_ctx(&rt, &ctx);
 *                    viscum_runtime_predict(&rt, &ctx, horizons, H, levels, L,
 *                                           work, V_q, A_q, n_reached);
 *
 * The model is trained offline (viscum_training.h).
 * It points to the storage of its n-gram table (pred.ngrams), which must stay valid as long as the model is used.
 * ============================================================ */

#ifndef VISCUM_RUNTIME_H
#define VISCUM_RUNTIME_H

#include <stdint.h>
#include <stdbool.h>

#include "viscum_motif.h"
#include "viscum_regime.h"
#include "viscum_prediction.h"

/* Trained model, as deployed on the device. */
typedef struct {
    viscum_motif_cfg_t  motif_cfg;          /* motif detection settings (the peak threshold is learnt) */
    viscum_regime_set_t regimes;            /* regimes and their exemplars */
    viscum_predictor_t  pred;               /* n-grams, residual and value range */
} viscum_model_t;

/* Memory (bytes) of the model on the device.
 * The model is read-only, so it can stay in flash. */
static inline uint32_t viscum_model_memory(const viscum_model_t *model)
{
    return (uint32_t)(sizeof(*model) - sizeof(model->regimes) - sizeof(model->pred)) + viscum_regime_memory(&model->regimes) + viscum_pred_memory(&model->pred);
}

/* Runtime state: the model, the motif detector and the sampling seed. */
typedef struct {
    const viscum_model_t   *model;
    viscum_motif_detector_t det;
    uint32_t                seed;           /* base seed of the path sampling */
} viscum_runtime_t;

/* RAM (bytes) of the runtime state and of its detection buffers.
 * The scratch buffer of a prediction is not included (see VISCUM_PRED_SCRATCH_BYTES). */
static inline uint32_t viscum_runtime_memory(const viscum_runtime_t *rt)
{
    return (uint32_t)(sizeof(*rt) + rt->det.cap * sizeof(viscum_motif_t) + rt->det.buf_cap * sizeof(viscum_sample_t));
}

/* Set up the runtime for model on buffers owned by the caller:
 *  - motifs[n_motifs]: the last closed motifs; needs n_motifs >= pred.cfg.hist_order;
 *  - samples[n_samples]: the samples of the motif in progress;
 *    n_samples should be at least max_dur / sampling period + 3, otherwise long motifs are cut early.
 * seed makes the predictions reproducible.
 * Returns false if an argument is invalid. */
bool     viscum_runtime_init(viscum_runtime_t *rt, const viscum_model_t *model, viscum_motif_t *motifs, uint32_t n_motifs, viscum_sample_t *samples, uint32_t n_samples, uint32_t seed);

/* Add the sample (t, p) to the motif detection.
 * A lost measurement (p = NAN) is ignored. */
void     viscum_runtime_update(viscum_runtime_t *rt, float t, float p);

/* Copy the most recent closed motifs, at most max_out of them, oldest first, to motifs, and the label of their regime to labels.
 * Returns the number of motifs copied. */
uint32_t viscum_runtime_extract_motifs(const viscum_runtime_t *rt, viscum_motif_t *motifs, uint8_t *labels, uint32_t max_out);

/* Fill ctx with the current state of the trace: the regime labels of the last closed motifs and the motif in progress.
 * Returns false if no sample has been added yet. */
bool     viscum_runtime_build_ctx(const viscum_runtime_t *rt, viscum_pred_ctx_t *ctx);

/* Predict the quantiles of the value and accumulated value at each horizon, as viscum_pred_quantiles does (see viscum_prediction.h for the arguments).
 * The sampling seed is derived from the runtime seed and ctx, so the same situation always gives the same quantiles. */
bool     viscum_runtime_predict(const viscum_runtime_t *rt, const viscum_pred_ctx_t *ctx, const float *horizons, uint32_t n_horizons, const float *levels, uint32_t n_levels, float *work, float *V_q, float *A_q, uint32_t *n_reached);

/* Sample paths as viscum_pred_paths does (see viscum_prediction.h for the arguments), with the same seed as viscum_runtime_predict.
 * The paths returned are thus the first n_paths of those behind the quantiles of viscum_runtime_predict for the same ctx. */
bool     viscum_runtime_paths(const viscum_runtime_t *rt, const viscum_pred_ctx_t *ctx, const float *horizons, uint32_t n_horizons, uint32_t n_paths, float *decay, float *V_paths, float *A_paths);

#endif /* VISCUM_RUNTIME_H */
