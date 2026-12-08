/* ============================================================
 * tasks.h - Downstream task decisions (host and device)
 *
 * Checkpointing (ckpt_*) and transmission (tx_*) decisions of the model on its sampled paths, each followed on its own (settings CKPT_*, TX_*).
 * prepare records them (pretasks.h), the device replays them to time them, downstream simulates the tasks (simulation.h).
 * ============================================================ */

#ifndef TASKS_H
#define TASKS_H

#include <stdint.h>
#include <stdbool.h>

#include "config_shared.h"
#include "viscum_runtime.h"

/* Model predictor of a task: set rt and paths (designated initialiser). */
typedef struct {
    const viscum_runtime_t *rt;
    float                  *paths;          /* VISCUM_PRED_PATH_FLOATS(model samples, TASK_MAX_HORIZONS): path harvests */
    float                   decay[TASK_MAX_HORIZONS];  /* scratch of viscum_runtime_paths */
} task_model_t;

/* Prediction horizons of a task:
 *  - checkpointing: k * CKPT_HORIZON_STEP, up to CKPT_DURATION;
 *  - transmission: slot k starts at horizon 2k (tx_start_time(k)) and ends at 2k + 1 (+ TX_DURATION). */
typedef struct {
    float    horizons[TASK_MAX_HORIZONS];
    uint32_t n_horizons;
} task_grid_t;

/* Slots committed at an announcement: start[0..n), increasing slot indices. */
typedef struct {
    uint32_t n;
    uint32_t start[TX_SLOTS];
} tx_plan_t;

/* Build both grids.
 * Return false (TASK_GRIDS_ERROR) on too many horizons, TX_DURATION or TX_LEAD <= 0, or TX_LEAD + TX_DURATION > TX_PERIOD / TX_SLOTS. */
bool task_grids_init(task_grid_t *ckpt, task_grid_t *tx);

/* Return whether a decision at stored energy e and task progress (s) needs a prediction: false if the task ends even without harvest. */
bool ckpt_needs_prediction(float e, float progress);

/* Return the model decision: true to checkpoint (also if the model cannot predict).
 * *predicted (may be NULL): ckpt_needs_prediction. */
bool ckpt_decide_model(const task_grid_t *g, task_model_t *tm, float e, float progress, bool *predicted);

/* Return the start of slot k after the announcement (s):
 * TX_LEAD + k * TX_PERIOD / TX_SLOTS. */
float tx_start_time(uint32_t k);

/* Return the plan packed in a uint32_t: byte k holds start[k] + 1, 0 past the last. */
uint32_t tx_plan_pack(const tx_plan_t *plan);

/* Return the plan of every slot. */
tx_plan_t tx_plan_all(void);

/* Return the share of the paths reaching the last horizon on which plan keeps every promise from stored energy e; NAN if none reaches it.
 * paths[h * n_paths + s]: accumulated harvest on g. share[k] (may be NULL): share of these paths serving slot k. */
float tx_plan_kept(const task_grid_t *g, const float *paths, uint32_t n_paths, float e, const tx_plan_t *plan, float *share);

/* Return the plan of a reactive policy: the walk of tx_predict_plan on one path of harvested power held at p (p = 0: stored energy alone). */
tx_plan_t tx_decide_held(const task_grid_t *g, float e, float p);

/* Predict the model plan from stored energy e on TX_PATHS paths sampled once: slot by slot, commit it if the reception succeeds on a share 1 - TX_RISK (and at least one) of the paths reaching the last horizon, then advance every path through it.
 * share: as tx_plan_kept.
 * Return false (no slot) if the model cannot predict. */
bool tx_predict_plan(const task_grid_t *g, task_model_t *tm, float e, tx_plan_t *plan, float *share);

/* Return the model plan (tx_predict_plan; no slot if it cannot predict). */
tx_plan_t tx_decide_model(const task_grid_t *g, task_model_t *tm, float e);

/* One model decision with a prediction, replayed by the device. */
typedef struct {
    uint32_t i;                             /* sample index (device: in the replay) */
    float    e;                             /* stored energy before the decision */
    float    progress;                      /* checkpointing: task in progress (s) */
    uint32_t choice;                        /* checkpointing: 1 to checkpoint; transmission: plan, tx_plan_pack */
} task_decision_t;

#endif /* TASKS_H */
