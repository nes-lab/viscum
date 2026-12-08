/* ============================================================
 * simulation.c - Simulation of the downstream tasks
 * ============================================================ */

#include <string.h>
#include <math.h>

#include "simulation.h"

_Static_assert(TASK_MAX_HORIZONS <= RUNTIME_MAX_HORIZONS, "TASK_MAX_HORIZONS beyond the work buffer of model_runtime_t (config_shared.h, config_host.h)");

/* ---------------- Common ---------------- */

/* Energy harvested between samples j - 1 and j (trapezoid, as trace_truth); *dt: interval. */
static float harvest_at(const trace_t *tr, uint32_t j, float *dt)
{
    *dt = (float)(tr->t[j] - tr->t[j - 1u]);
    return 0.5f * (tr->p[j - 1u] + tr->p[j]) * *dt;
}

/* Model predictor of a run, fed every test sample. */
typedef struct {
    model_runtime_t *runtime;
    task_model_t     tm;
    uint32_t         seed;                  /* sampling seed */
    float            p_last;                /* last measured value */
} sim_model_t;

/* Start a run.
 * False on a too short trace or failed init. */
static bool sim_start(sim_model_t *sm, const trace_t *tr, uint32_t n_train, const viscum_model_t *model, model_runtime_t *runtime, uint32_t seed)
{
    if (n_train + 1u >= tr->n || !model_runtime_init(runtime, model, tr, seed)) {
        return false;
    }
    sm->runtime = runtime;
    sm->seed = seed;
    sm->tm = model_runtime_task_model(runtime);
    sm->p_last = 0.0f;
    return true;
}

/* Feed test sample i (model restarted cold per block; devices carry on across blocks as one harvest).
 * Returns the harvest since the previous sample over *dt; false for the first or an unreadable sample. */
static bool sim_step(sim_model_t *sm, const trace_t *tr, uint32_t n_train, uint32_t i, float *harvest, float *dt)
{
    float p;
    if (!model_runtime_feed(sm->runtime, sm->runtime->rt.model, tr, i, sm->seed, &p)) {
        return false;
    }
    sm->p_last = p;
    if (i == n_train) {
        return false;
    }
    *harvest = harvest_at(tr, i, dt);
    return true;
}

/* ---------------- Checkpointing ---------------- */

/* Device of one policy. */
typedef struct {
    float e;                                /* stored energy              */
    float progress;                         /* task computation done (s)   */
    float saved;                            /* progress at the last checkpoint */
    bool  on;
    bool  decided;                          /* already decided for this task */
} ckpt_device_t;

typedef enum {
    CKPT_STEP_RUN = 0,
    CKPT_STEP_DONE,                              /* task completed             */
    CKPT_STEP_FAIL                               /* brown-out                  */
} ckpt_step_t;

/* Name of policy pol. */
static const char *ckpt_policy_name(uint32_t pol)
{
    switch (pol) {
    case CKPT_NEVER:  return "never";
    case CKPT_ALWAYS: return "always";
    case CKPT_MODEL:  return MODEL_NAME;
    case CKPT_ORACLE: return "oracle";
    default:          return "?";
    }
}

/* Advance the device by dt with energy harvest. */
static ckpt_step_t ckpt_device_step(ckpt_device_t *d, float harvest, float dt)
{
    /* Off: recharge, restart at CKPT_E_ON (restore if checkpointed) */
    if (!d->on) {
        d->e = fminf(d->e + harvest, CKPT_E_MAX);
        if (d->e >= CKPT_E_ON) {
            d->on = true;
            if (d->saved > 0.0f) {
                d->e -= CKPT_RESTORE_ENERGY;
            }
        }
        return CKPT_STEP_RUN;
    }

    /* On: fail below CKPT_E_OFF (back to the last checkpoint) */
    d->e = fminf(d->e + harvest - CKPT_POWER * dt, CKPT_E_MAX);
    if (d->e <= CKPT_E_OFF) {
        d->e = fmaxf(d->e, 0.0f);
        d->on = false;
        d->progress = d->saved;
        return CKPT_STEP_FAIL;
    }

    /* Complete the task after CKPT_DURATION */
    d->progress += dt;
    if (d->progress >= CKPT_DURATION) {
        d->progress = 0.0f;
        d->saved = 0.0f;
        d->decided = false;
        return CKPT_STEP_DONE;
    }
    return CKPT_STEP_RUN;
}

/* True if the task in progress finishes without checkpoint after sample i (exact future; reaching the trace end counts as finishing). */
static bool ckpt_oracle_finishes(const trace_t *tr, uint32_t i, ckpt_device_t d)
{
    for (uint32_t j = i + 1u; j < tr->n; j++) {
        float dt;
        float harvest = harvest_at(tr, j, &dt);
        ckpt_step_t ev = ckpt_device_step(&d, harvest, dt);
        if (ev != CKPT_STEP_RUN) {
            return ev == CKPT_STEP_DONE;
        }
    }
    return true;
}

/* Decision of policy pol at sample i (true: checkpoint).
 * finishes: oracle truth; *predicted: the model predicted (and paid).
 * The model predicts from the energy left after decide_cost. */
static bool ckpt_decide(uint32_t pol, const ckpt_device_t *d, bool finishes, const task_grid_t *g, task_model_t *tm, float decide_cost,
                        bool *predicted)
{
    *predicted = false;
    switch (pol) {
    case CKPT_NEVER:  return false;
    case CKPT_ALWAYS: return true;
    case CKPT_MODEL:  return ckpt_decide_model(g, tm, d->e - decide_cost, d->progress, predicted);
    default:          return !finishes;     /* oracle */
    }
}

/* Record an event (log NULL allowed; drops when full). */
static void ckpt_log_event(ckpt_log_t *log, uint32_t i, uint32_t pol, uint32_t kind)
{
    if (log != NULL && log->n_events < log->events_capacity) {
        log->events[log->n_events++] = (ckpt_event_t){ .i = i, .pol = (uint8_t)pol, .kind = (uint8_t)kind };
    }
}

bool ckpt_run(const trace_t *tr, uint32_t n_train, const viscum_model_t *model, model_runtime_t *runtime, uint32_t seed, const task_grid_t *g, float decide_cost, ckpt_result_t *res, ckpt_log_t *log)
{
    /* --- Init model and devices --- */
    sim_model_t sm;
    if (!sim_start(&sm, tr, n_train, model, runtime, seed)) {
        return false;
    }
    (void)memset(res, 0, sizeof(*res));
    if (log != NULL) {
        log->n_events = 0u;
    }
    ckpt_device_t dev[N_CKPT_POLICIES];
    for (uint32_t pol = 0u; pol < N_CKPT_POLICIES; pol++) {
        dev[pol] = (ckpt_device_t){ .e = CKPT_E_INIT, .progress = 0.0f, .saved = 0.0f, .on = (CKPT_E_INIT > CKPT_E_OFF), .decided = false };
    }

    /* --- Run every device on the test part --- */
    for (uint32_t i = n_train; i < tr->n; i++) {
        /* Feed the sample to the model */
        float harvest, dt;
        if (!sim_step(&sm, tr, n_train, i, &harvest, &dt)) {
            continue;
        }

        for (uint32_t pol = 0u; pol < N_CKPT_POLICIES; pol++) {
            ckpt_device_t *d = &dev[pol];
            ckpt_stats_t *st = &res->stats[pol];

            /* Step the device, count failures and completions */
            bool was_on = d->on;
            float unsaved = d->progress - d->saved;
            st->compute_cost += was_on ? CKPT_POWER * dt : 0.0f;   /* task runs while on */
            ckpt_step_t ev = ckpt_device_step(d, harvest, dt);
            if (!was_on && d->on) {
                st->ckpt_cost += (d->saved > 0.0f) ? CKPT_RESTORE_ENERGY : 0.0f;
                ckpt_log_event(log, i, pol, CKPT_EV_ON);
            }
            if (ev == CKPT_STEP_FAIL) {
                st->failures++;
                st->lost += unsaved;
                ckpt_log_event(log, i, pol, CKPT_EV_FAIL);
            } else if (ev == CKPT_STEP_DONE) {
                st->completed++;
                ckpt_log_event(log, i, pol, CKPT_EV_DONE);
            }

            /* Decide once per task below the critical threshold, if unsaved progress exceeds the break-even */
            if (d->e >= CKPT_E_CRIT) {
                d->decided = false;
            }
            if (d->on && d->e < CKPT_E_CRIT && !d->decided && d->progress - d->saved >= CKPT_DECIDE_MIN_UNSAVED) {
                d->decided = true;
                bool finishes = ckpt_oracle_finishes(tr, i, *d);
                st->decisions++;
                bool predicted;
                bool checkpoint = ckpt_decide(pol, d, finishes, g, &sm.tm, decide_cost, &predicted);
                if (predicted) {
                    d->e -= decide_cost;    /* brown-out: at the next sample */
                    st->decide_cost += decide_cost;
                    finishes = ckpt_oracle_finishes(tr, i, *d);    /* oracle sees the decision cost too */
                }
                if (checkpoint) {
                    d->e -= CKPT_ENERGY;
                    d->saved = d->progress;
                    st->checkpoints++;
                    st->ckpt_cost += CKPT_ENERGY;
                    st->useless += finishes ? 1u : 0u;
                    ckpt_log_event(log, i, pol, finishes ? CKPT_EV_USELESS : CKPT_EV_NEEDED);
                } else {
                    st->missed += finishes ? 0u : 1u;
                    ckpt_log_event(log, i, pol, finishes ? CKPT_EV_GO_ON : CKPT_EV_MISSED);
                }
            }

            if (log != NULL && i - n_train - 1u < log->capacity) {
                log->e[(size_t)(i - n_train - 1u) * N_CKPT_POLICIES + pol] = d->e;
            }
        }
    }
    return true;
}

/* Checkpointing table columns (ckpt_col_t order) and groups. */
static const report_col_t CKPT_COLS[N_CKPT_COLS] = {
    { "tasks",            "%.1f", "%.1f", 13, false },
    { "tasks %",          "%.1f", "%.1f", 11, false },
    { "failures",         "%.1f", "%.1f", 11, false },
    { "lost (s)",         "%.2f", "%.2f", 13, false },
    { "lost %",           "%.1f", "%.1f", 13, true  },
    { "decisions",        "%.1f", "%.1f", 13, false },
    { "ckpts",            "%.1f", "%.1f", 11, false },
    { "missed",           "%.1f", "%.1f", 11, false },
    { "useless",          "%.1f", "%.1f", 11, false },
    { "ckpt acc %",       "%.1f", "%.1f", 11, true  },
    { "compute cost (uJ)", "%.1f", "%.1f", 19, false },
    { "ckpt cost (uJ)",   "%.2f", "%.2f", 17, false },
    { "decide cost (uJ)", "%.4g", "%.2g", 19, false },
    { "total cost (uJ)",  "%.1f", "%.1f", 19, false },
    { "per task (uJ)",    "%.1f", "%.1f", 15, false },
};
static const char *const CKPT_GROUPS[] = { "execution", "decisions (scored against the oracle)", "energy" };

void ckpt_accumulate(const ckpt_result_t *res, ckpt_table_t *t)
{
    const ckpt_stats_t *oracle = &res->stats[CKPT_ORACLE];
    for (uint32_t pol = 0u; pol < N_CKPT_POLICIES; pol++) {
        const ckpt_stats_t *st = &res->stats[pol];
        run_stat_t *c = t->col[pol];
        run_stat_add(&c[CKPT_COL_TASKS], st->completed);
        run_stat_add(&c[CKPT_COL_TASKS_PCT], (oracle->completed > 0u) ? 100.0 * st->completed / oracle->completed : NAN);
        run_stat_add(&c[CKPT_COL_FAILURES], st->failures);
        run_stat_add(&c[CKPT_COL_LOST], st->lost);
        run_stat_add(&c[CKPT_COL_LOST_PCT], (oracle->lost > 0.0f) ? -100.0 * ((double)st->lost / oracle->lost - 1.0) : NAN);
        run_stat_add(&c[CKPT_COL_DECISIONS], st->decisions);
        run_stat_add(&c[CKPT_COL_CKPTS], st->checkpoints);
        run_stat_add(&c[CKPT_COL_MISSED], st->missed);
        run_stat_add(&c[CKPT_COL_USELESS], st->useless);
        run_stat_add(&c[CKPT_COL_ACC], (st->decisions > 0u) ? 100.0 * (1.0 - (double)(st->missed + st->useless) / st->decisions) : 100.0);
        run_stat_add(&c[CKPT_COL_COMPUTE_COST], st->compute_cost);
        run_stat_add(&c[CKPT_COL_CKPT_COST], st->ckpt_cost);
        run_stat_add(&c[CKPT_COL_DECIDE_COST], st->decide_cost);
        double total_cost = (double)st->compute_cost + st->ckpt_cost + st->decide_cost;
        run_stat_add(&c[CKPT_COL_TOTAL_COST], total_cost);
        run_stat_add(&c[CKPT_COL_TASK_COST], (st->completed > 0u) ? total_cost / st->completed : NAN);
    }
}

void ckpt_report(const ckpt_table_t *t)
{
    report_printf("\ncheckpointing\n");
    report_table_header("policy", CKPT_COLS, N_CKPT_COLS, CKPT_GROUPS, NULL);
    for (uint32_t pol = 0u; pol < N_CKPT_POLICIES; pol++) {
        if (pol == CKPT_NEVER || pol == CKPT_MODEL) {
            report_table_rule(CKPT_COLS, N_CKPT_COLS);  /* before model and oracle */
        }
        report_table_row(ckpt_policy_name(pol), CKPT_COLS, t->col[pol], N_CKPT_COLS, NULL);
    }
    report_table_rule(CKPT_COLS, N_CKPT_COLS);
}

/* ---------------- Transmission ---------------- */

/* Device of one transmission policy. */
typedef struct {
    float     e;                            /* stored energy              */
    bool      on;
    bool      sending;
    float     sent;                         /* transmission time done (s) */
    uint32_t  slot;                         /* slot being sent (of plan)   */
    tx_plan_t plan;                         /* committed at the last announcement */
    uint32_t  handled;                      /*   of them already started or broken (bit k: slot k) */
    double    t_announce;                   /* last announcement time (s)  */
} tx_device_t;

/* Name of policy pol. */
const char *tx_policy_name(uint32_t pol)
{
    switch (pol) {
    case TX_ALWAYS:    return "always";
    case TX_STORED:    return "stored";
    case TX_HELD:      return "held";
    case TX_MODEL:     return MODEL_NAME;
    case TX_ORACLE:    return "oracle";
    default:           return "?";
    }
}

/* Advance device d to sample j: recharge, transmit (off below TX_E_OFF, done after TX_DURATION), restart at TX_E_ON, then start due slots (off or busy breaks the promise).
 * ORs this sample's outcomes into *served, *broken. */
static void tx_advance(tx_device_t *d, const trace_t *tr, uint32_t j, uint32_t *served, uint32_t *broken)
{
    /* --- Stored energy and transmission in progress --- */
    float dt, harvest = harvest_at(tr, j, &dt);
    d->e = fminf(d->e + harvest - (d->sending ? TX_POWER * dt : 0.0f), TX_E_MAX);   /* sending implies on */
    if (d->sending) {
        d->sent += dt;
        if (d->e <= TX_E_OFF) {
            d->e = fmaxf(d->e, 0.0f);
            d->on = false;
            d->sending = false;
            *broken |= 1u << d->slot;
        } else if (d->sent >= TX_DURATION - TIME_EPS) {
            d->sending = false;
            *served |= 1u << d->slot;
        }
    }
    d->on = d->on || (d->e >= TX_E_ON);

    /* --- Start due slots --- */
    float t = (float)(tr->t[j] - d->t_announce);
    for (uint32_t k = 0u; k < d->plan.n; k++) {
        uint32_t bit = 1u << k;
        if ((d->handled & bit) != 0u || t < tx_start_time(d->plan.start[k]) - TIME_EPS) {
            continue;
        }
        d->handled |= bit;
        if (d->on && !d->sending) {
            d->sending = true;
            d->sent = 0.0f;
            d->slot = k;
        } else {
            *broken |= bit;
        }
    }
}

/* Commit device d at sample i to the slots of plan. */
static void tx_commit(tx_device_t *d, const trace_t *tr, uint32_t i, const tx_plan_t *plan)
{
    d->plan = *plan;
    d->handled = 0u;
    d->t_announce = tr->t[i];
}

/* Replay copy d from its announcement at sample i (committed to plan) up to the next announcement (and any transmission in progress) or the trace end.
 * Outputs as tx_replay. */
static void tx_replay_device(const trace_t *tr, uint32_t i, tx_device_t d, const tx_plan_t *plan, uint32_t *served, uint32_t *broken, float *e_out, uint32_t n_out)
{
    tx_commit(&d, tr, i, plan);
    uint32_t s = 0u, b = 0u, k = 0u;
    for (uint32_t j = i + 1u; j < tr->n && (tr->t[j] - tr->t[i] < (double)TX_PERIOD || d.sending); j++, k++) {
        tx_advance(&d, tr, j, &s, &b);
        if (e_out != NULL && k < n_out) {
            e_out[k] = d.e;
        }
    }
    for (; e_out != NULL && k < n_out; k++) {
        e_out[k] = NAN;
    }
    if (served != NULL) {
        *served = s;
    }
    if (broken != NULL) {
        *broken = b;
    }
}

void tx_replay(const trace_t *tr, uint32_t i, float e, const tx_plan_t *plan, uint32_t *served, uint32_t *broken, float *e_out, uint32_t n_out)
{
    tx_device_t d = { .e = e, .on = true };
    tx_replay_device(tr, i, d, plan, served, broken, e_out, n_out);
}

/* Oracle plan at sample i: the largest slot subset fully kept on the exact harvest (first in bit order on ties); none if the trace ends before the last horizon. */
static tx_plan_t tx_oracle_plan(const trace_t *tr, uint32_t i, const task_grid_t *g, const tx_device_t *d)
{
    /* --- Exact harvest from sample i to every horizon (trace_truth) --- */
    float acc[TASK_MAX_HORIZONS];
    tx_plan_t best = { .n = 0u };               /* no slot: no promise to break */
    for (uint32_t h = 0u; h < g->n_horizons; h++) {
        float p;
        if (!trace_truth(tr, i, g->horizons[h], &p, &acc[h])) {
            return best;
        }
    }

    /* --- Exhaustive search over slot subsets --- */
    for (uint32_t mask = 1u; mask < (1u << TX_SLOTS); mask++) {
        tx_plan_t plan = { .n = 0u };
        for (uint32_t k = 0u; k < TX_SLOTS; k++) {
            if ((mask >> k) & 1u) {
                plan.start[plan.n++] = k;
            }
        }
        if (plan.n > best.n && tx_plan_kept(g, acc, 1u, d->e, &plan, NULL) == 1.0f) {
            best = plan;
        }
    }
    return best;
}

/* Plan of policy pol at sample i (the model plans with the energy left after its decision); p: last measured power. */
static tx_plan_t tx_decide(uint32_t pol, const trace_t *tr, uint32_t i, const tx_device_t *d, float p, const task_grid_t *g, task_model_t *tm)
{
    switch (pol) {
    case TX_ALWAYS: return tx_plan_all();
    case TX_STORED: return tx_decide_held(g, d->e, 0.0f);
    case TX_HELD:   return tx_decide_held(g, d->e, p);
    case TX_MODEL:  return tx_decide_model(g, tm, d->e);
    default:        return tx_oracle_plan(tr, i, g, d);
    }
}

/* Replay copy d committed to plan; count served slots and broken promises. */
static void tx_replay_counts(const trace_t *tr, uint32_t i, tx_device_t d, const tx_plan_t *plan, uint32_t *served, uint32_t *broken)
{
    uint32_t s, b;
    tx_replay_device(tr, i, d, plan, &s, &b, NULL, 0u);
    *served = (uint32_t)__builtin_popcount(s);
    *broken = (uint32_t)__builtin_popcount(b);
}

/* Record announcement i of device d (log NULL allowed; drops when full):
 * oracle/model/held plans and outcomes, model path shares. */
static void tx_log_announce(tx_log_t *log, const trace_t *tr, uint32_t i, const tx_device_t *d, float p, const task_grid_t *g, task_model_t *tm)
{
    if (log == NULL || log->n_announces >= log->capacity) {
        return;
    }
    tx_announce_log_t *an = &log->announces[log->n_announces++];
    an->i = i;
    an->e = d->e;
    an->plan_oracle = tx_oracle_plan(tr, i, g, d);
    tx_replay_counts(tr, i, *d, &an->plan_oracle, &an->served_oracle, &an->broken_oracle);
    an->pred_ok = tx_predict_plan(g, tm, d->e, &an->plan_model, an->share);
    tx_replay_counts(tr, i, *d, &an->plan_model, &an->served_model, &an->broken_model);
    an->plan_held = tx_decide_held(g, d->e, p);
    tx_replay_counts(tr, i, *d, &an->plan_held, &an->served_held, &an->broken_held);
}

bool tx_run(const trace_t *tr, uint32_t n_train, const viscum_model_t *model, model_runtime_t *runtime, uint32_t seed, const task_grid_t *g, float decide_cost, tx_result_t *res, tx_log_t *log)
{
    /* --- Init model and devices --- */
    sim_model_t sm;
    if (!sim_start(&sm, tr, n_train, model, runtime, seed)) {
        return false;
    }
    (void)memset(res, 0, sizeof(*res));
    if (log != NULL) {
        log->n_announces = 0u;
    }
    tx_device_t dev[N_TX_POLICIES];
    for (uint32_t pol = 0u; pol < N_TX_POLICIES; pol++) {
        dev[pol] = (tx_device_t){ .e = TX_E_INIT, .on = (TX_E_INIT > TX_E_OFF), .t_announce = tr->t[n_train] };
    }
    double next_announce = tr->t[n_train] + (double)TX_PERIOD;

    /* --- Run every device on the test part --- */
    for (uint32_t i = n_train; i < tr->n; i++) {
        /* Feed the sample to the model */
        float harvest, dt;
        if (!sim_step(&sm, tr, n_train, i, &harvest, &dt)) {
            continue;
        }
        res->harvest += harvest;
        bool announce = (tr->t[i] >= next_announce);
        next_announce += announce ? (double)TX_PERIOD : 0.0;

        for (uint32_t pol = 0u; pol < N_TX_POLICIES; pol++) {
            tx_device_t *d = &dev[pol];
            tx_stats_t *st = &res->stats[pol];

            /* Advance device and slots, add up energy and outcomes */
            st->send_cost += d->sending ? TX_POWER * dt : 0.0f;
            uint32_t served = 0u, broken = 0u;
            tx_advance(d, tr, i, &served, &broken);
            st->served += (uint32_t)__builtin_popcount(served);
            st->broken += (uint32_t)__builtin_popcount(broken);
            if (!announce) {
                continue;
            }

            /* Announce (none if off); the model skips if paying its decision would brown it out, else pays first and plans with what is left */
            st->announcements++;
            tx_plan_t plan = { .n = 0u };
            if (!d->on) {
                st->missed++;
            } else if (pol == TX_MODEL && d->e - decide_cost <= TX_E_OFF) {
                st->skipped++;
            } else {
                if (pol == TX_MODEL) {
                    tx_log_announce(log, tr, i, d, sm.p_last, g, &sm.tm);
                    d->e -= decide_cost;
                    st->decide_cost += decide_cost;
                }
                plan = tx_decide(pol, tr, i, d, sm.p_last, g, &sm.tm);
            }
            tx_commit(d, tr, i, &plan);
            st->committed += plan.n;
        }
    }
    return true;
}

/* Transmission table columns (tx_col_t order) and groups. */
static const report_col_t TX_COLS[N_TX_COLS] = {
    { "announcements", "%.1f", "%.1f", 13, false },
    { "missed",        "%.1f", "%.1f", 11, false },
    { "skipped",       "%.1f", "%.1f", 11, true  },
    { "committed",     "%.1f", "%.1f", 13, false },
    { "served",        "%.1f", "%.1f", 13, false },
    { "served %",      "%.1f", "%.1f", 11, false },
    { "broken",        "%.1f", "%.1f", 11, false },
    { "broken %",      "%.1f", "%.1f", 11, true  },
    { "decide cost %", "%.1f", "%.1f", 13, true  },
    { TX_NET_TITLE_A,  "%.1f", "%.1f", 13, false },
    { TX_PER_TITLE_A,  "%.1f", "%.1f", 16, false },
    { TX_NET_TITLE_B,  "%.1f", "%.1f", 13, false },
    { TX_PER_TITLE_B,  "%.1f", "%.1f", 16, false },
};
static const char *const TX_GROUPS[] = { "announcements", "slots", "energy", "net slots (served - lambda x broken)" };

/* Add net slots at lambda and harvested energy per net slot to columns net, per of c. */
static void tx_add_net(run_stat_t *c, tx_col_t net, tx_col_t per, const tx_stats_t *st, double harvest, double lambda)
{
    double n = (double)st->served - lambda * st->broken;
    run_stat_add(&c[net], n);
    run_stat_add(&c[per], (n > 0.0) ? harvest / n : NAN);
}

void tx_accumulate(const tx_result_t *res, tx_table_t *t)
{
    const tx_stats_t *oracle = &res->stats[TX_ORACLE];
    for (uint32_t pol = 0u; pol < N_TX_POLICIES; pol++) {
        const tx_stats_t *st = &res->stats[pol];
        run_stat_t *c = t->col[pol];
        double total_cost = (double)st->send_cost + st->decide_cost;
        run_stat_add(&c[TX_COL_ANNOUNCEMENTS], st->announcements);
        run_stat_add(&c[TX_COL_MISSED], st->missed);
        run_stat_add(&c[TX_COL_SKIPPED], st->skipped);
        run_stat_add(&c[TX_COL_COMMITTED], st->committed);
        run_stat_add(&c[TX_COL_SERVED], st->served);
        /* Shares of resolved slots: the last announcement's may outlast the trace */
        uint32_t resolved = st->served + st->broken;
        run_stat_add(&c[TX_COL_SERVED_PCT], (resolved > 0u) ? 100.0 * st->served / resolved : 0.0);
        run_stat_add(&c[TX_COL_BROKEN], st->broken);
        run_stat_add(&c[TX_COL_BROKEN_PCT], (resolved > 0u) ? 100.0 * st->broken / resolved : 0.0);
        run_stat_add(&c[TX_COL_DECIDE_PCT], (total_cost > 0.0) ? 100.0 * st->decide_cost / total_cost : 0.0);
        tx_add_net(c, TX_COL_NET_A, TX_COL_PER_A, st, res->harvest, (double)TX_NET_LAMBDA_A);
        tx_add_net(c, TX_COL_NET_B, TX_COL_PER_B, st, res->harvest, (double)TX_NET_LAMBDA_B);

        /* Utility at every lambda, relative to the oracle's served slots */
        for (uint32_t s = 0u; s <= TX_UTIL_STEPS; s++) {
            double lambda = (double)TX_UTIL_LAMBDA_MAX * s / TX_UTIL_STEPS;
            run_stat_add(&t->util[pol][s], (oracle->served > 0u) ? 100.0 * ((double)st->served - lambda * st->broken) / oracle->served : NAN);
        }
    }
}

void tx_utility(const tx_table_t *t, tx_utility_t *u)
{
    /* --- U is linear in lambda: line from the grid end points --- */
    for (uint32_t pol = 0u; pol < N_TX_POLICIES; pol++) {
        u->a[pol] = run_stat_mean(&t->util[pol][0]);
        u->b[pol] = (u->a[pol] - run_stat_mean(&t->util[pol][TX_UTIL_STEPS])) / (double)TX_UTIL_LAMBDA_MAX;
        u->lambda0[pol] = (u->b[pol] > 0.0) ? u->a[pol] / u->b[pol] : INFINITY;
    }

    /* --- Intersect the half-lines where the model beats each non-oracle policy --- */
    u->lo = 0.0;
    u->hi = INFINITY;
    for (uint32_t pol = 0u; pol < N_TX_POLICIES; pol++) {
        if (pol == TX_MODEL || pol == TX_ORACLE) {
            continue;
        }
        double da = u->a[pol] - u->a[TX_MODEL], db = u->b[pol] - u->b[TX_MODEL];
        if (db > 0.0) {
            u->lo = fmax(u->lo, da / db);           /* model wins beyond */
        } else if (db < 0.0) {
            u->hi = fmin(u->hi, da / db);           /* model wins below */
        } else if (da > 0.0) {
            u->lo = INFINITY;                       /* same slope, pol above: never */
        }
    }
}

void tx_report(const tx_table_t *t)
{
    report_printf("\ntransmission\n");
    report_table_header("policy", TX_COLS, N_TX_COLS, TX_GROUPS, NULL);
    for (uint32_t pol = 0u; pol < N_TX_POLICIES; pol++) {
        if (pol == TX_ALWAYS || pol == TX_MODEL) {
            report_table_rule(TX_COLS, N_TX_COLS);      /* before model and oracle */
        }
        report_table_row(tx_policy_name(pol), TX_COLS, t->col[pol], N_TX_COLS, NULL);
    }
    report_table_rule(TX_COLS, N_TX_COLS);

    /* --- Utilities and the model's best lambda interval --- */
    tx_utility_t u;
    tx_utility(t, &u);
    report_printf("\nutility U(lambda) = (served - lambda x broken) / served of the oracle (%%), mean over the runs:\n"
                  "  U = a - lambda x b, a = served / served of the oracle,\n"
                  "                      b = broken / served of the oracle (not the broken %%: of the committed slots)\n"
                  "  lambda0 = a / b: break-even price (U = 0, worse than not transmitting beyond; inf: no promise broken)\n");
    for (uint32_t pol = 0u; pol < N_TX_POLICIES; pol++) {
        report_printf("  %-*s U = %6.1f - lambda x %6.2f   lambda0 = %6.2f   (%.1f broken / %.1f served by the oracle)\n", REPORT_NAME_WIDTH, tx_policy_name(pol),
                      u.a[pol], u.b[pol], u.lambda0[pol], run_stat_mean(&t->col[pol][TX_COL_BROKEN]), run_stat_mean(&t->col[TX_ORACLE][TX_COL_SERVED]));
    }
    if (u.lo > u.hi) {
        report_printf("  %s: never the highest utility but the oracle's\n", MODEL_NAME);
    } else if (isinf(u.hi)) {
        report_printf("  %s: highest utility but the oracle's for lambda >= %.2f\n", MODEL_NAME, u.lo);
    } else {
        report_printf("  %s: highest utility but the oracle's for lambda in [%.2f, %.2f]\n", MODEL_NAME, u.lo, u.hi);
    }
}
