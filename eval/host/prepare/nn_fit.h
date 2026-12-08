/* ============================================================
 * nn_fit.h - Training of the MLP baseline (host only)
 *
 * Trains baseline_nn_t once for every horizon up to NN_H_MAX (horizon is an input), shared by every baselines_fit grid.
 *  - Samples: every stride training samples once the window is full; targets (value, mean value) at NN_FIT_HORIZONS horizons, normalised by the training range; the last NN_VALID_FRAC validate.
 *  - Training: mean pinball loss over NN_OUTPUTS quantiles, Adam on NN_BATCH batches, one random horizon per sample and epoch; early stop (NN_PATIENCE), best epoch kept; best width of NN_HIDDEN_VALUES.
 *    Deterministic (NN_SEED).
 * ============================================================ */

#ifndef NN_FIT_H
#define NN_FIT_H

#include <stdint.h>
#include <stdbool.h>

#include "trace.h"
#include "baselines.h"

/* Train the MLP on [0, n_train) into nn; weights in w[NN_MAX_WEIGHTS] (nn->w = w).
 * False on a too short training part or out of memory. */
bool nn_fit(baseline_nn_t *nn, float *w, const trace_t *tr, uint32_t n_train);

#endif /* NN_FIT_H */
