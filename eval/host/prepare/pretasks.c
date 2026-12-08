/* ============================================================
 * pretasks.c - Replay of the device, prepared on the host
 * ============================================================ */

#include <stdio.h>
#include <math.h>

#include "pretasks.h"
#include "model_runtime.h"

uint32_t pretasks_replay_samples(const trace_t *tr, uint32_t n_train)
{
    if (n_train >= tr->n) {
        return 0u;
    }
    uint32_t n = (uint32_t)(REPLAY_DURATION / (float)trace_period(tr)) + 1u;
    uint32_t end = trace_block_end(tr, n_train);     /* within the first test block */
    return (n_train + n <= end) ? n : end - n_train;
}

/* Log the model's checkpoint decision at sample i from a random state needing a prediction. */
static void ckpt_state(pretask_t *task, uint32_t i, const task_grid_t *g, task_model_t *tm, uint32_t *rng)
{
    /* Progress, then energy up to the highest one needing a prediction */
    float progress = viscum_rng_uniform(rng) * CKPT_DURATION;
    float e_hi = fminf(CKPT_E_CRIT, CKPT_E_OFF + CKPT_POWER * (CKPT_DURATION - progress));
    float e = CKPT_E_OFF + viscum_rng_uniform(rng) * (e_hi - CKPT_E_OFF);
    if (task->n >= PRETASK_MAX_DECISIONS || !ckpt_needs_prediction(e, progress)) {
        return;
    }

    bool checkpoint = ckpt_decide_model(g, tm, e, progress, NULL);
    task->dec[task->n++] = (task_decision_t){ .i = i, .e = e, .progress = progress, .choice = checkpoint ? 1u : 0u };
}

/* Log the model's transmission plan at sample i from a random state. */
static void tx_state(pretask_t *task, uint32_t i, const task_grid_t *g, task_model_t *tm, uint32_t *rng)
{
    float e = TX_E_OFF + viscum_rng_uniform(rng) * (TX_E_MAX - TX_E_OFF);
    if (task->n >= PRETASK_MAX_DECISIONS) {
        return;
    }
    tx_plan_t plan = tx_decide_model(g, tm, e);
    task->dec[task->n++] = (task_decision_t){ .i = i, .e = e, .progress = 0.0f, .choice = tx_plan_pack(&plan) };
}

bool pretasks_run(const trace_t *tr, uint32_t n_train, const viscum_model_t *model, pretasks_t *out)
{
    static model_runtime_t runtime;
    static task_grid_t ckpt_grid;
    static task_grid_t tx_grid;

    /* --- Init the task grids and the runtime --- */
    if (!task_grids_init(&ckpt_grid, &tx_grid)) {
        fputs(TASK_GRIDS_ERROR, stderr);
        return false;
    }
    uint32_t n = pretasks_replay_samples(tr, n_train);
    if (n == 0u || !model_runtime_init(&runtime, model, tr, RNG_SEED)) {
        fputs(TASK_START_ERROR, stderr);
        return false;
    }

    /* --- Replay as the device: update the runtime, then decide --- */
    task_model_t tm = model_runtime_task_model(&runtime);
    out->ckpt.n = 0u;
    out->tx.n = 0u;
    uint32_t rng = PRETASK_SEED;
    double next = tr->t[n_train] + (double)PRETASK_PERIOD;
    for (uint32_t i = n_train; i < n_train + n; i++) {
        float t, p;
        if (!trace_read(tr, i, &t, &p)) {
            continue;
        }
        viscum_runtime_update(&runtime.rt, t, p);

        /* Every PRETASK_PERIOD s, one decision per task */
        if (tr->t[i] < next) {
            continue;
        }
        next += (double)PRETASK_PERIOD;
        ckpt_state(&out->ckpt, i, &ckpt_grid, &tm, &rng);
        tx_state(&out->tx, i, &tx_grid, &tm, &rng);
    }
    return true;
}
