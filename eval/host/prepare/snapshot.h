/* ============================================================
 * snapshot.h - Prediction snapshots (debug)
 *
 * Full prediction of every method at a few test instants: every SNAP_PERIOD s (regular) and the SNAP_WORST highest model scores (worst), replayed and written to prepare/snapshots/.
 * ============================================================ */

#ifndef SNAPSHOT_H
#define SNAPSHOT_H

#include <stdint.h>
#include <stdbool.h>

#include "config_prepare.h"
#include "trace.h"
#include "baselines.h"
#include "model_runtime.h"

/* Everything needed to replay one prediction after the test. */
typedef struct {
    uint32_t          i;                    /* sample index           */
    float             scores[N_METHODS];    /* mean normalised pinball loss   */
    float             vs[N_METHODS];        /* normalised variogram score */
    viscum_pred_ctx_t ctx;                  /* prediction situation   */
    baseline_context_t base_ctx;             /* baselines situation    */
    uint32_t          n_motifs;             /* closed motifs          */
    viscum_motif_t    motifs[RUNTIME_MOTIF_CAPACITY];
    uint8_t           labels[RUNTIME_MOTIF_CAPACITY];
} snapshot_t;

/* Kept snapshots: regular ones, and the worst ones (highest scores). */
typedef struct {
    snapshot_t regular[SNAP_MAX_REGULAR];
    snapshot_t worst[SNAP_WORST];
    uint32_t   n_regular;
    uint32_t   n_worst;
    double     t_next_regular;              /* next regular instant   */
    uint32_t   n_fan;                       /* fan grid: horizons s * SNAP_HORIZON_STEP, s = 1..n_fan */
    float      fan[BASE_MAX_HORIZONS];
    baselines_t      base;                  /* fitted on the fan grid */
    baseline_context_t base_ctx;             /* started cold at each test block, updated with every test sample (caller) */
} snapshot_store_t;

/* Clear the store (regular snapshots from t_first) and fit the baselines on the fan grid; the caller updates base_ctx.
 * False if the fit fails. */
bool snapshot_reset(snapshot_store_t *store, const trace_t *tr, uint32_t n_train, double t_first, const baseline_nn_t *nn);

/* Offer the prediction at sample i as a regular and/or worst snapshot.
 * scores, vs: [N_METHODS] normalised PL and VS (model PL ranks worst). */
void snapshot_offer(snapshot_store_t *store, const trace_t *tr, const viscum_runtime_t *rt, const viscum_pred_ctx_t *ctx, uint32_t i, const float *scores, const float *vs);

/* Replay and write the snapshots (regular, then worst first: sorted in place).
 * mr's quantiles are overwritten. */
bool snapshot_export(snapshot_store_t *store, const trace_t *tr, model_runtime_t *mr);

#endif /* SNAPSHOT_H */
