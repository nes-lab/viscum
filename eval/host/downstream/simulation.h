/* ============================================================
 * simulation.h - Simulation of the downstream tasks
 *
 * Checkpointing and transmission on the test part: each policy (reactive, model with its decision cost, oracle on the exact future) runs its own device on the same trace.
 * Each run seeds the model once; tables give mean and std over DEFAULT_RUNS runs.
 * ============================================================ */

#ifndef SIMULATION_H
#define SIMULATION_H

#include <stdint.h>
#include <stdbool.h>

#include "config_downstream.h"
#include "trace.h"
#include "tasks.h"
#include "report.h"
#include "model_runtime.h"

/* ---------------- Checkpointing ---------------- */

/* Statistics of one checkpointing policy. */
typedef struct {
    uint32_t completed;                     /* tasks                      */
    uint32_t failures;
    float    lost;                          /* computation lost to failures (s) */
    uint32_t decisions;
    uint32_t checkpoints;
    uint32_t missed;                        /* no checkpoint, then a failure */
    uint32_t useless;                       /* checkpoint, the task would have ended */
    float    compute_cost;                  /* computation energy, lost included */
    float    ckpt_cost;                     /* checkpoint + restore energy */
    float    decide_cost;                   /* model decision energy      */
} ckpt_stats_t;

typedef struct {
    ckpt_stats_t stats[N_CKPT_POLICIES];
} ckpt_result_t;

/* Event of a run, for the figures (kind: CKPT_EV_*). */
typedef struct {
    uint32_t i;                             /* sample index               */
    uint8_t  pol;
    uint8_t  kind;
} ckpt_event_t;

/* Optional run recording (caller buffers): stored energy per policy after each test sample, e[(i - n_train - 1) * N_CKPT_POLICIES + pol] up to capacity samples, and the first events_capacity events. */
typedef struct {
    float        *e;
    uint32_t      capacity;
    ckpt_event_t *events;
    uint32_t      events_capacity;
    uint32_t      n_events;
} ckpt_log_t;

/* Columns of the checkpointing table. */
typedef enum {
    CKPT_COL_TASKS = 0, CKPT_COL_TASKS_PCT, CKPT_COL_FAILURES, CKPT_COL_LOST, CKPT_COL_LOST_PCT,
    CKPT_COL_DECISIONS, CKPT_COL_CKPTS, CKPT_COL_MISSED, CKPT_COL_USELESS, CKPT_COL_ACC,
    CKPT_COL_COMPUTE_COST, CKPT_COL_CKPT_COST, CKPT_COL_DECIDE_COST, CKPT_COL_TOTAL_COST, CKPT_COL_TASK_COST,
    N_CKPT_COLS
} ckpt_col_t;

/* Per-policy, per-column statistics over the runs. */
typedef struct {
    run_stat_t col[N_CKPT_POLICIES][N_CKPT_COLS];
} ckpt_table_t;

/* Run every policy on samples [n_train, n) (log: NULL allowed).
 * The runtime is reset with seed; g: prediction grid; decide_cost: energy of one model decision.
 * False on a too short trace or failed init. */
bool ckpt_run(const trace_t *tr, uint32_t n_train, const viscum_model_t *model, model_runtime_t *runtime, uint32_t seed, const task_grid_t *g, float decide_cost, ckpt_result_t *res, ckpt_log_t *log);

/* Add run res to table t. */
void ckpt_accumulate(const ckpt_result_t *res, ckpt_table_t *t);

/* Print the policy table. */
void ckpt_report(const ckpt_table_t *t);

/* ---------------- Transmission ---------------- */

/* Statistics of one transmission policy. */
typedef struct {
    uint32_t announcements;                 /*                            */
    uint32_t missed;                        /* device off at the announcement */
    uint32_t skipped;                       /* too little energy to pay the model decision */
    uint32_t committed;                     /* slots promised             */
    uint32_t served;                        /* promises kept              */
    uint32_t broken;                        /* brown-out in the slot or device off at its start */
    float    send_cost;                     /* transmission energy, failed included */
    float    decide_cost;                   /* model decision energy      */
} tx_stats_t;

typedef struct {
    tx_stats_t stats[N_TX_POLICIES];
    double     harvest;                     /* harvested over the test part (same for all) */
} tx_result_t;

/* One model-device announcement, for the figures: oracle, model and held plans with their exact outcomes (tx_replay) from the same state (before the decision cost), and the share of model paths serving each slot (pred_ok: prediction succeeded). */
typedef struct {
    uint32_t  i;                            /* sample index               */
    float     e;                            /* stored energy              */
    tx_plan_t plan_oracle, plan_model, plan_held;
    uint32_t  served_oracle, served_model, served_held;   /* slots served (count) */
    uint32_t  broken_oracle, broken_model, broken_held;   /* promises broken (count) */
    float     share[TX_SLOTS];
    bool      pred_ok;
} tx_announce_log_t;

/* Optional run recording (caller buffers): first capacity announcements. */
typedef struct {
    tx_announce_log_t *announces;
    uint32_t           capacity;
    uint32_t           n_announces;
} tx_log_t;

/* Replay a device from announcement sample i (stored energy e, committed to plan) up to the next announcement.
 * Outputs, each NULL allowed:
 * served/broken bitmasks (bit k: slot k), e_out[k < n_out] stored energy after sample i + 1 + k (NAN beyond the replay). */
void tx_replay(const trace_t *tr, uint32_t i, float e, const tx_plan_t *plan, uint32_t *served, uint32_t *broken, float *e_out, uint32_t n_out);

/* Columns of the transmission table. */
typedef enum {
    TX_COL_ANNOUNCEMENTS = 0, TX_COL_MISSED, TX_COL_SKIPPED,
    TX_COL_COMMITTED, TX_COL_SERVED, TX_COL_SERVED_PCT, TX_COL_BROKEN, TX_COL_BROKEN_PCT,
    TX_COL_DECIDE_PCT,
    TX_COL_NET_A, TX_COL_PER_A, TX_COL_NET_B, TX_COL_PER_B,
    N_TX_COLS
} tx_col_t;

/* As ckpt_table_t, plus utility U at lambda = TX_UTIL_LAMBDA_MAX * s / TX_UTIL_STEPS, s = 0..TX_UTIL_STEPS. */
typedef struct {
    run_stat_t col[N_TX_POLICIES][N_TX_COLS];
    run_stat_t util[N_TX_POLICIES][TX_UTIL_STEPS + 1u];
} tx_table_t;

/* Utility lines U = a - lambda * b (a, b: mean served and broken, % of oracle served).
 * [lo, hi]: lambdas where the model is best apart from the oracle (hi may be INFINITY; lo > hi: never).
 * lambda0 = a / b:
 * break-even beyond which not transmitting is better (INFINITY if b = 0). */
typedef struct {
    double a[N_TX_POLICIES], b[N_TX_POLICIES], lambda0[N_TX_POLICIES];
    double lo, hi;
} tx_utility_t;

/* Run every policy, as ckpt_run. */
bool tx_run(const trace_t *tr, uint32_t n_train, const viscum_model_t *model, model_runtime_t *runtime, uint32_t seed, const task_grid_t *g, float decide_cost, tx_result_t *res, tx_log_t *log);

/* Add run res to table t. */
void tx_accumulate(const tx_result_t *res, tx_table_t *t);

/* Print the policy table, utilities and the model's best lambda interval. */
void tx_report(const tx_table_t *t);

/* Compute utility lines and the model interval from t. */
void tx_utility(const tx_table_t *t, tx_utility_t *u);

/* Name of transmission policy pol (TX_*). */
const char *tx_policy_name(uint32_t pol);

#endif /* SIMULATION_H */
