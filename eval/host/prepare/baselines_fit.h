/* ============================================================
 * baselines_fit.h - Fitting of the baselines (host only)
 *
 * At a list of horizons: AR(p) order (BIC) and coefficients, EWMA time constant (grid search) on the fit part, then every baseline's error quantiles on the calibration part (last BASE_CALIB_FRAC training blocks).
 * Nothing crosses a block junction.
 * The MLP is trained beforehand (nn_fit.h) and only referenced.
 * ============================================================ */

#ifndef BASELINES_FIT_H
#define BASELINES_FIT_H

#include <stdint.h>
#include <stdbool.h>

#include "trace.h"
#include "baselines.h"

/* Stride of the fitted training samples: ceil(n_train / BASE_MAX_FIT), at least BASE_FIT_STRIDE (also used by nn_fit). */
uint32_t baselines_fit_stride(uint32_t n_train);

/* Fit every baseline on [0, n_train) at n_horizons horizons (<= BASE_MAX_HORIZONS, <= nn->h_max); nn is kept by reference.
 * Print the cause and return false on failure. */
bool baselines_fit(baselines_t *b, const trace_t *tr, uint32_t n_train, const float *horizons, uint32_t n_horizons, const baseline_nn_t *nn);

#endif /* BASELINES_FIT_H */
