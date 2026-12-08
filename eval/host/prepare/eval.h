/* ============================================================
 * eval.h - Evaluation of the predictions
 *
 * The runtime runs on the test part; every EVAL_PERIOD s it predicts the EVAL_LEVELS quantiles at every grid horizon, scored against the trace (metrics.h) alongside the baselines.
 * The variogram score rates the joint prediction over the grid (comonotone quantile draws).
 * Repeated over runs (seed RUN_SEED): scores are mean +- std.
 * Exports metrics.csv, vs.csv and the snapshots (first run).
 * ============================================================ */

#ifndef EVAL_H
#define EVAL_H

#include <stdint.h>
#include <stdbool.h>

#include "config_prepare.h"
#include "trace.h"
#include "metrics.h"
#include "baselines.h"
#include "run_stat.h"
#include "viscum_runtime.h"

/* Evaluation table columns; those before EVAL_COL_VS also per horizon. */
typedef enum {
    EVAL_COL_COVER = 0,                     /* truths outside the 95 % interval (%) */
    EVAL_COL_SHARP,                         /* sharpness (%)              */
    EVAL_COL_PL,                            /* normalised pinball loss    */
    EVAL_COL_SKILL,                         /* PL skill vs persistence (%) */
    EVAL_COL_VS,                            /* normalised variogram score */
    EVAL_COL_VS_SKILL,                      /* VS skill vs persistence (%) */
    N_EVAL_COLS
} eval_col_t;

/* Scores and characteristics of every method. */
typedef struct {
    /* --- Current run --- */
    eval_metrics_t metrics[N_METHODS][N_HORIZONS];
    double         vs[N_METHODS];           /* normalised variogram score, summed over n_vs instants */
    uint32_t       n_vs;                    /* instants with every horizon of the grid scored */
    double         time_s[N_METHODS];       /* host time of the predictions */
    uint32_t       n_pred[N_METHODS];
    /* --- Over the runs: one value per run --- */
    uint32_t       n_runs;
    run_stat_t     table[N_METHODS][N_EVAL_COLS];            /* evaluation table: averaged over the grid */
    run_stat_t     horizon[N_HORIZONS][N_METHODS][EVAL_COL_VS];  /* metrics.csv */
    run_stat_t     time_us[N_METHODS];      /* host time per prediction and horizon */
    /* --- Methods --- */
    uint32_t       mem_static[N_METHODS];   /* on-device, read-only once trained (bytes) */
    uint32_t       mem_ram[N_METHODS];      /* on-device, state, buffers and prediction scratch (bytes) */
    char           params[N_METHODS][EVAL_PARAMS_LEN];
} eval_result_t;

/* Fit the baselines on [0, n_train), run them and the model on [n_train, n) n_runs times (seed RUN_SEED(k)) and score them; snap:
 * write the first run's snapshots.
 * Memory is reported for device_baselines (replay horizons).
 * Return false if the sensor rate does not divide the evaluation period (--sample-rate). */
bool eval_run(const trace_t *tr, uint32_t n_train, const viscum_model_t *model, const baseline_nn_t *nn, const baselines_t *device_baselines, uint32_t n_runs, bool snap, eval_result_t *res);

/* Print the evaluation table, one "robust: method=NAME pl=X pl_std=X ..." line per method (--robust, parsed by eval/host/robust/robust.py). */
void eval_robust_report(const eval_result_t *res);

/* Print the methods and evaluation tables (grid-averaged, mean ± std over runs); write metrics.csv (per horizon and method) and vs.csv. */
bool eval_report(const eval_result_t *res);

/* Run the model alone on [n_train, n) for tuning, no export.
 * *pl: mean normalised pinball loss over the horizons; *cost: mean thread CPU time of one prediction (all horizons), in us. */
bool eval_tune(const trace_t *tr, uint32_t n_train, const viscum_model_t *model, float *pl, double *cost);

#endif /* EVAL_H */
