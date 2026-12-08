/* ============================================================
 * tasks.c - Downstream tasks: decisions (host and device)
 * ============================================================ */

#include <math.h>

#include "tasks.h"

/* Number of checkpointing horizons covering the remaining time at progress (s). */
static uint32_t ckpt_horizons(float progress)
{
    return (uint32_t)ceilf((CKPT_DURATION - progress) / CKPT_HORIZON_STEP - TIME_EPS);
}

/* Build the checkpointing grid; return false on too many horizons. */
static bool ckpt_grid_init(task_grid_t *g)
{
    g->n_horizons = ckpt_horizons(0.0f);
    if (g->n_horizons == 0u || g->n_horizons > TASK_MAX_HORIZONS) {
        return false;
    }
    for (uint32_t h = 0u; h < g->n_horizons; h++) {
        g->horizons[h] = fminf((float)(h + 1u) * CKPT_HORIZON_STEP, CKPT_DURATION);
    }
    return true;
}

_Static_assert(TX_PATHS >= 1u, "TX_PATHS: at least 1 (config_shared.h)");
_Static_assert(TX_SLOTS >= 1u && TX_SLOTS <= TX_MAX_SLOTS, "TX_SLOTS: in [1, TX_MAX_SLOTS], a plan is packed in a uint32_t, TX_SLOT_BITS bits per slot (config_shared.h)");

float tx_start_time(uint32_t k)
{
    return TX_LEAD + (float)k * TX_PERIOD / (float)TX_SLOTS;
}

/* Build the transmission grid; return false on too many horizons, a reception of no duration, or slots not fitting between two announcements. */
static bool tx_grid_init(task_grid_t *g)
{
    /* Check the slots fit in a period */
    g->n_horizons = 2u * TX_SLOTS;
    if (!(TX_DURATION > 0.0f) || !(TX_LEAD > 0.0f)
        || TX_LEAD + TX_DURATION > TX_PERIOD / (float)TX_SLOTS + TIME_EPS || g->n_horizons > TASK_MAX_HORIZONS) {
        return false;
    }

    /* Place the start and the end of every slot */
    for (uint32_t k = 0u; k < TX_SLOTS; k++) {
        g->horizons[2u * k] = tx_start_time(k);
        g->horizons[2u * k + 1u] = tx_start_time(k) + TX_DURATION;
    }
    return true;
}

bool task_grids_init(task_grid_t *ckpt, task_grid_t *tx)
{
    return ckpt_grid_init(ckpt) && tx_grid_init(tx);
}

/* Sample the accumulated harvest of min(n_paths, n_samples) paths at the first n_h horizons into tm->paths[h * n + s] (NAN past its end).
 * Return n, 0 if the model cannot predict. */
static uint32_t task_predict_paths(task_model_t *tm, const float *horizons, uint32_t n_h, uint32_t n_paths)
{
    viscum_pred_ctx_t ctx;
    uint32_t n = tm->rt->model->pred.cfg.n_samples;
    n = (n_paths < n) ? n_paths : n;
    if (!viscum_runtime_build_ctx(tm->rt, &ctx) || !viscum_runtime_paths(tm->rt, &ctx, horizons, n_h, n, tm->decay, NULL, tm->paths)) {
        return 0u;
    }
    return n;
}

/* Return whether the task ends on a share 1 - CKPT_RISK of the paths:
 * energy above CKPT_E_OFF at every remaining horizon (capped at CKPT_E_MAX).
 * A path stopped early counts as a failure. */
static bool ckpt_predict_finishes(const task_grid_t *g, task_model_t *tm, float e, float progress)
{
    /* --- Sample the harvest of the paths up to the end of the task --- */
    uint32_t n_h = ckpt_horizons(progress);
    n_h = (n_h < 1u) ? 1u : (n_h > g->n_horizons) ? g->n_horizons : n_h;  /* clamp to [1, n_horizons] */
    uint32_t n_s = task_predict_paths(tm, g->horizons, n_h, tm->rt->model->pred.cfg.n_samples);
    if (n_s == 0u) {
        return false;
    }

    /* --- Follow the stored energy of every path from horizon to horizon --- */
    uint32_t finished = 0u;
    for (uint32_t s = 0u; s < n_s; s++) {
        float e_s = e, acc_prev = 0.0f, h_prev = 0.0f;
        bool alive = true;
        for (uint32_t h = 0u; h < n_h && alive; h++) {
            /* Harvest minus consumption, capped; NAN (stopped path): failure */
            float acc = tm->paths[h * n_s + s];
            e_s = fminf(e_s + (acc - acc_prev) - CKPT_POWER * (g->horizons[h] - h_prev), CKPT_E_MAX);
            alive = !isnan(acc) && e_s > CKPT_E_OFF;
            acc_prev = acc;
            h_prev = g->horizons[h];
        }
        finished += alive ? 1u : 0u;
    }
    return finished > 0u && (float)finished >= (1.0f - CKPT_RISK) * (float)n_s;
}

bool ckpt_needs_prediction(float e, float progress)
{
    /* The task ends even without harvest (the harvest is never negative): no prediction */
    return !(e - CKPT_POWER * (CKPT_DURATION - progress) > CKPT_E_OFF);
}

bool ckpt_decide_model(const task_grid_t *g, task_model_t *tm, float e, float progress, bool *predicted)
{
    bool needed = ckpt_needs_prediction(e, progress);
    if (predicted != NULL) {
        *predicted = needed;
    }
    return needed && !ckpt_predict_finishes(g, tm, e, progress);
}

uint32_t tx_plan_pack(const tx_plan_t *plan)
{
    uint32_t packed = 0u;
    for (uint32_t k = 0u; k < plan->n; k++) {
        packed |= (plan->start[k] + 1u) << (TX_SLOT_BITS * k);
    }
    return packed;
}

tx_plan_t tx_plan_all(void)
{
    tx_plan_t plan = { .n = TX_SLOTS };
    for (uint32_t k = 0u; k < TX_SLOTS; k++) {
        plan.start[k] = k;
    }
    return plan;
}

/* Device state on one path. */
typedef struct {
    float e;
    bool  on;
} tx_path_state_t;

/* Advance st from horizon h - 1 (announcement if h = 0) to h: harvest, minus the reception if receiving, capped at TX_E_MAX.
 * A reception ending at or below TX_E_OFF fails (device off: return false); back on at TX_E_ON. */
static bool tx_path_step(const float *acc, uint32_t stride, uint32_t h, bool receiving, tx_path_state_t *st)
{
    float harvest = acc[h * stride] - ((h > 0u) ? acc[(h - 1u) * stride] : 0.0f);
    st->e = fminf(st->e + harvest - (receiving ? TX_POWER * TX_DURATION : 0.0f), TX_E_MAX);
    bool ok = !(receiving && st->e <= TX_E_OFF);
    if (!ok) {
        st->e = fmaxf(st->e, 0.0f);
        st->on = false;
    }
    st->on = st->on || (st->e >= TX_E_ON);
    return ok;
}

/* Advance st through slot k (horizon 2k, reached, to 2k + 1), receiving if asked and on; return whether served. */
static bool tx_path_slot(const float *acc, uint32_t stride, uint32_t k, bool receive, tx_path_state_t *st)
{
    bool receiving = receive && st->on;
    return tx_path_step(acc, stride, 2u * k + 1u, receiving, st) && receiving;
}

/* Follow one path from stored energy e through the slots of plan (acc[h * stride]: accumulated harvest).
 * Return the served slots, *broken the broken promises (bit k: slot k of plan). */
static uint32_t tx_path_outcome(const float *acc, uint32_t stride, float e, const tx_plan_t *plan, uint32_t *broken)
{
    tx_path_state_t st = { .e = e, .on = true };
    uint32_t served = 0u, fail = 0u, next = 0u;
    for (uint32_t k = 0u; k < TX_SLOTS; k++) {
        /* Recharge up to the slot start, then go through it (receiving if planned) */
        (void)tx_path_step(acc, stride, 2u * k, false, &st);
        bool committed = (next < plan->n && plan->start[next] == k);
        bool ok = tx_path_slot(acc, stride, k, committed, &st);
        if (committed) {
            served |= ok ? (1u << next) : 0u;
            fail |= ok ? 0u : (1u << next);
            next++;
        }
    }
    *broken = fail;
    return served;
}

float tx_plan_kept(const task_grid_t *g, const float *paths, uint32_t n_paths, float e, const tx_plan_t *plan, float *share)
{
    /* --- Follow every path reaching the last horizon, count those keeping every promise --- */
    const float *last = &paths[(g->n_horizons - 1u) * n_paths];
    uint32_t served[TX_SLOTS] = {0u}, reached = 0u, kept = 0u;
    for (uint32_t p = 0u; p < n_paths; p++) {
        if (isnan(last[p])) {
            continue;
        }
        reached++;
        uint32_t b, s = tx_path_outcome(&paths[p], n_paths, e, plan, &b);
        kept += (b == 0u) ? 1u : 0u;
        for (uint32_t k = 0u; k < plan->n; k++) {
            served[k] += (s >> k) & 1u;
        }
    }

    /* --- Share of these paths serving each slot --- */
    for (uint32_t k = 0u; share != NULL && k < plan->n; k++) {
        share[k] = (reached > 0u) ? (float)served[k] / (float)reached : NAN;
    }
    return (reached > 0u) ? (float)kept / (float)reached : NAN;
}

/* Commit in *plan the slots of one walk over paths[h * n_paths + s], all from stored energy e (see tx_predict_plan).
 * Return false (no slot) if no path reaches the last horizon or n_paths > TX_PATHS. */
static bool tx_plan_commit(const task_grid_t *g, const float *paths, uint32_t n_paths, float e, tx_plan_t *plan)
{
    /* --- Keep the paths reaching the last horizon (a stopped path has no outcome) --- */
    plan->n = 0u;
    const float *last = &paths[(g->n_horizons - 1u) * n_paths];
    uint32_t reached = 0u;
    tx_path_state_t st[TX_PATHS];
    if (n_paths > TX_PATHS) {
        return false;
    }
    for (uint32_t p = 0u; p < n_paths; p++) {
        reached += isnan(last[p]) ? 0u : 1u;
        st[p] = (tx_path_state_t){ .e = e, .on = true };
    }
    if (reached == 0u) {
        return false;
    }

    /* --- Slot by slot: commit if a trial reception succeeds on a share 1 - TX_RISK, then advance every path --- */
    for (uint32_t k = 0u; k < TX_SLOTS; k++) {
        uint32_t served = 0u;
        for (uint32_t p = 0u; p < n_paths; p++) {
            if (isnan(last[p])) {
                continue;
            }
            (void)tx_path_step(&paths[p], n_paths, 2u * k, false, &st[p]);
            tx_path_state_t trial = st[p];
            served += tx_path_slot(&paths[p], n_paths, k, true, &trial) ? 1u : 0u;
        }
        bool commit = served > 0u && (float)served >= (1.0f - TX_RISK) * (float)reached;
        for (uint32_t p = 0u; p < n_paths; p++) {
            if (!isnan(last[p])) {
                (void)tx_path_slot(&paths[p], n_paths, k, commit, &st[p]);
            }
        }
        if (commit) {
            plan->start[plan->n++] = k;
        }
    }
    return true;
}

tx_plan_t tx_decide_held(const task_grid_t *g, float e, float p)
{
    float acc[TASK_MAX_HORIZONS];
    for (uint32_t h = 0u; h < g->n_horizons; h++) {
        acc[h] = p * g->horizons[h];
    }
    tx_plan_t plan;
    (void)tx_plan_commit(g, acc, 1u, e, &plan);
    return plan;
}

bool tx_predict_plan(const task_grid_t *g, task_model_t *tm, float e, tx_plan_t *plan, float *share)
{
    /* --- Sample the paths once at every horizon, commit the slots --- */
    plan->n = 0u;
    uint32_t n_s = task_predict_paths(tm, g->horizons, g->n_horizons, TX_PATHS);
    if (n_s == 0u || !tx_plan_commit(g, tm->paths, n_s, e, plan)) {
        return false;
    }

    /* --- Share of the paths serving each slot --- */
    if (share != NULL) {
        (void)tx_plan_kept(g, tm->paths, n_s, e, plan, share);
    }
    return true;
}

tx_plan_t tx_decide_model(const task_grid_t *g, task_model_t *tm, float e)
{
    tx_plan_t plan;
    (void)tx_predict_plan(g, tm, e, &plan, NULL);
    return plan;
}
