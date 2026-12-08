/* ============================================================
 * viscum_training.h - Model training (offline only)
 *
 * From the motifs of a training trace:
 *  - viscum_train_regimes: regime clustering and exemplars,
 *  - viscum_train_ngrams (then optionally the compact table),
 *  - viscum_train_residuals: observation residual.
 * The caller sets the detection threshold and the value range.
 * ============================================================ */

#ifndef VISCUM_TRAINING_H
#define VISCUM_TRAINING_H

#include <stdint.h>
#include <stdbool.h>

#include "viscum_motif.h"
#include "viscum_regime.h"
#include "viscum_prediction.h"

/* Fit up to n_regimes regimes on detected motifs[n]; return the number fitted (empty clusters dropped).
 *  1. K-means on the normalised features (deterministic init spread along the duration).
 *  2. Exemplars: up to n_exemplars members per regime, evenly subsampled in time, weight 1.
 *  3. Optional (medoids): refine them by k-medoids, weight each by its cluster size, drop the empty ones.
 * labels[n] gets each motif's label (1..fitted).
 * Work buffers:
 * feat[n * VISCUM_FEAT_DIM], order[n], work[2 n] (medoids only, else may be NULL). */
uint32_t viscum_train_regimes(viscum_regime_set_t *rs, const viscum_motif_t *motifs,
                              uint32_t n, uint32_t n_regimes, uint32_t n_exemplars,
                              float w_dur, bool medoids, uint8_t *labels, float *feat,
                              uint32_t *order, uint32_t *work);

/* Learn the n-grams of labels[n] (not crossing label 0) and the unigram.
 *  1. Count every n-gram in the work table work[n_work].
 *  2. Copy those seen >= ngram_min_obs times to the predictor table, by increasing order then decreasing count, up to VISCUM_NGRAM_MAX_LOAD.
 * Return the number of distinct n-grams counted (0 on bad args). */
uint32_t viscum_train_ngrams(viscum_predictor_t *pred, const uint8_t *labels, uint32_t n, viscum_ngram_t *work, uint32_t n_work);

/* Optional, after viscum_train_ngrams: build the compact table of the n-grams seen >= ngram_min_obs times, read instead of the hash table.
 * storage[n_bytes]: 2 + n_regimes bytes per n-gram, 2-byte aligned.
 * Counts above VISCUM_QUANT_MAX are rescaled (non-zero stays non-zero).
 * False (hash table kept) if labels/order don't fit the keys or the storage is too small. */
bool     viscum_train_compact_ngrams(viscum_predictor_t *pred, uint32_t n_regimes, void *storage, uint32_t n_bytes);

/* Learn the observation residual (VISCUM_RESID_POINTS quantiles, levels 0..1) into pred->resid; prediction adds one draw per path at the horizon.
 * res[n] = measured minus motif value, sorted in place. */
bool     viscum_train_residuals(viscum_predictor_t *pred, float *res, uint32_t n);

#endif /* VISCUM_TRAINING_H */
