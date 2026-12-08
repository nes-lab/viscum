/* ============================================================
 * figures.c - Figures of the task simulation
 * ============================================================ */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#include "config_downstream.h"
#include "figures.h"
#include "report.h"

bool task_logs_alloc(ckpt_log_t *ckpt, tx_log_t *tx, uint32_t n_test)
{
    *ckpt = (ckpt_log_t){ .e = malloc((size_t)n_test * N_CKPT_POLICIES * sizeof(float)),
                          .capacity = n_test,
                          .events = malloc(CKPT_LOG_EVENTS * sizeof(ckpt_event_t)),
                          .events_capacity = CKPT_LOG_EVENTS };
    *tx = (tx_log_t){ .announces = malloc(TX_LOG_ANNOUNCES * sizeof(tx_announce_log_t)),
                      .capacity = TX_LOG_ANNOUNCES };
    if (ckpt->e == NULL || ckpt->events == NULL || tx->announces == NULL) {
        fprintf(stderr, "task figures: out of memory\n");
        task_logs_free(ckpt, tx);
        return false;
    }

    for (size_t k = 0u; k < (size_t)n_test * N_CKPT_POLICIES; k++) {
        ckpt->e[k] = NAN;                   /* unrecorded: gaps in the curves */
    }
    return true;
}

void task_logs_free(ckpt_log_t *ckpt, tx_log_t *tx)
{
    free(ckpt->e);
    free(ckpt->events);
    free(tx->announces);
    ckpt->e = NULL;
    ckpt->events = NULL;
    tx->announces = NULL;
}

/* ---------------- Checkpointing ---------------- */

/* Checkpointing panels: model, always, oracle, never.
 * Windows are chosen on the first N_CKPT_ALIGN_LANES only (never is shown, not compared). */
enum { CKPT_LANE_MODEL = 0, CKPT_LANE_ALWAYS, CKPT_LANE_ORACLE, CKPT_LANE_NEVER, N_CKPT_LANES };
#define N_CKPT_ALIGN_LANES 3u
static const uint32_t CKPT_LANE_POLICY[N_CKPT_LANES] = { CKPT_MODEL, CKPT_ALWAYS, CKPT_ORACLE, CKPT_NEVER };

/* Candidate window, with its score and selection criteria. */
typedef struct {
    double t0, t1;
    int    score;
    bool   aligned;
    bool   ordered;
} ckpt_window_t;

/* Lane of policy pol, N_CKPT_LANES if not shown. */
static uint32_t ckpt_lane(uint32_t pol)
{
    for (uint32_t l = 0u; l < N_CKPT_LANES; l++) {
        if (CKPT_LANE_POLICY[l] == pol) {
            return l;
        }
    }
    return N_CKPT_LANES;
}

/* Wrong decision: useless or missed checkpoint. */
static bool ckpt_wrong(uint8_t kind)
{
    return kind == CKPT_EV_USELESS || kind == CKPT_EV_MISSED;
}

static bool ckpt_is_checkpoint(uint8_t kind)
{
    return kind == CKPT_EV_NEEDED || kind == CKPT_EV_USELESS;
}

static bool ckpt_is_decision(uint8_t kind)
{
    return ckpt_is_checkpoint(kind) || kind == CKPT_EV_GO_ON || kind == CKPT_EV_MISSED;
}

/* Score: wrong decisions of always minus those of the model in [t0, t1]. */
static int ckpt_score(const trace_t *tr, const ckpt_log_t *log, double t0, double t1)
{
    int score = 0;
    for (uint32_t k = 0u; k < log->n_events; k++) {
        const ckpt_event_t *ev = &log->events[k];
        if (tr->t[ev->i] >= t0 && tr->t[ev->i] <= t1 && ckpt_wrong(ev->kind)) {
            score += (ev->pol == CKPT_ALWAYS) ? 1 : (ev->pol == CKPT_MODEL) ? -1 : 0;
        }
    }
    return score;
}

/* True if all compared lanes store the same energy (within tolerance) after sample i. */
static bool ckpt_aligned(uint32_t n_train, const ckpt_log_t *log, uint32_t i)
{
    if (i <= n_train || i - n_train - 1u >= log->capacity) {
        return false;
    }
    const float *e = &log->e[(size_t)(i - n_train - 1u) * N_CKPT_POLICIES];
    float e_ref = e[CKPT_LANE_POLICY[0]];
    for (uint32_t l = 1u; l < N_CKPT_ALIGN_LANES; l++) {
        if (!(fabsf(e[CKPT_LANE_POLICY[l]] - e_ref) <= CKPT_PLOT_ALIGN_TOL * CKPT_E_MAX)) {   /* NaN: not aligned */
            return false;
        }
    }
    return true;
}

/* Clip span [a, b] to [t0, t1]; if non-empty, add a lost span to lost[lane] and write it to f (NULL allowed; times from t0). */
static void ckpt_span(FILE *f, double a, double b, uint32_t lane, uint32_t kind, double t0, double t1, double *lost)
{
    a = fmax(a, t0);
    b = fmin(b, t1);
    if (b <= a) {
        return;
    }
    if (kind == CKPT_SPAN_LOST) {
        lost[lane] += b - a;
    }
    if (f != NULL) {
        fprintf(f, "%.6f %.6f %u %u\n", a - t0, b - t0, lane, kind);
    }
}

/* Split each lane's time in [t0, t1] into CKPT_SPAN_* spans: off (failure to restart), useful (safe point to checkpoint or completion), lost (safe point to failure).
 * Sums lost[N_CKPT_LANES]; f: NULL allowed. */
static void ckpt_spans(FILE *f, const trace_t *tr, uint32_t n_train, const ckpt_log_t *log, double t0, double t1,
                       double *lost)
{
    /* Every lane starts on at the first test sample, as in ckpt_run */
    double t_mark[N_CKPT_LANES];
    bool on[N_CKPT_LANES];
    for (uint32_t l = 0u; l < N_CKPT_LANES; l++) {
        t_mark[l] = tr->t[n_train];
        on[l] = (CKPT_E_INIT > CKPT_E_OFF);
        lost[l] = 0.0;
    }

    /* Close a span at each restart, failure, checkpoint and completion */
    for (uint32_t k = 0u; k < log->n_events; k++) {
        const ckpt_event_t *ev = &log->events[k];
        uint32_t lane = ckpt_lane(ev->pol);
        if (lane == N_CKPT_LANES) {
            continue;
        }
        double t = tr->t[ev->i];
        if (ev->kind == CKPT_EV_ON) {
            ckpt_span(f, t_mark[lane], t, lane, CKPT_SPAN_OFF, t0, t1, lost);
            on[lane] = true;
        } else if (ev->kind == CKPT_EV_FAIL) {
            ckpt_span(f, t_mark[lane], t, lane, CKPT_SPAN_LOST, t0, t1, lost);
            on[lane] = false;
        } else if (ckpt_is_checkpoint(ev->kind) || ev->kind == CKPT_EV_DONE) {
            ckpt_span(f, t_mark[lane], t, lane, CKPT_SPAN_USEFUL, t0, t1, lost);
        } else {
            continue;
        }
        t_mark[lane] = t;
    }

    /* Last span: no failure until the end counts as useful (as the oracle) */
    for (uint32_t l = 0u; l < N_CKPT_LANES; l++) {
        ckpt_span(f, t_mark[l], tr->t[tr->n - 1u], l, on[l] ? CKPT_SPAN_USEFUL : CKPT_SPAN_OFF, t0, t1, lost);
    }
}

/* True if lost computation in [t0, t1] strictly decreases: always > model > oracle. */
static bool ckpt_ordered(const trace_t *tr, uint32_t n_train, const ckpt_log_t *log, double t0, double t1)
{
    double lost[N_CKPT_LANES];
    ckpt_spans(NULL, tr, n_train, log, t0, t1, lost);
    return lost[CKPT_LANE_ALWAYS] > lost[CKPT_LANE_MODEL] && lost[CKPT_LANE_MODEL] > lost[CKPT_LANE_ORACLE];
}

/* Select up to CKPT_PLOT_WINDOWS non-overlapping windows into win:
 * ordered first, then aligned, then highest positive score.
 * Returns the count. */
static uint32_t ckpt_select(const trace_t *tr, uint32_t n_train, const ckpt_log_t *log, ckpt_window_t *win)
{
    /* --- Candidates: around each model decision, positive score --- */
    double t_first = tr->t[n_train + 1u], t_last = tr->t[tr->n - 1u];
    ckpt_window_t *cand = malloc((log->n_events + 1u) * sizeof(ckpt_window_t));
    if (cand == NULL) {
        return 0u;
    }
    uint32_t n_cand = 0u;
    for (uint32_t k = 0u; k < log->n_events; k++) {
        const ckpt_event_t *ev = &log->events[k];
        if (ev->pol != CKPT_MODEL || !ckpt_is_decision(ev->kind)) {
            continue;
        }

        /* Start at the latest aligned sample keeping the decision in view, else centre on the decision */
        double t_dec = tr->t[ev->i];
        double t0 = fmax(t_dec - 0.5 * CKPT_PLOT_SPAN, t_first);
        bool aligned = false;
        for (uint32_t j = ev->i; j > n_train && t_dec - tr->t[j] <= CKPT_PLOT_ALIGN_SPAN * CKPT_PLOT_SPAN; j--) {
            if (ckpt_aligned(n_train, log, j)) {
                t0 = tr->t[j];
                aligned = true;
                break;
            }
        }
        double t1 = fmin(t0 + CKPT_PLOT_SPAN, t_last);
        int score = ckpt_score(tr, log, t0, t1);
        if (score > 0) {
            cand[n_cand++] = (ckpt_window_t){ .t0 = t0, .t1 = t1, .score = score, .aligned = aligned,
                                              .ordered = ckpt_ordered(tr, n_train, log, t0, t1) };
        }
    }

    /* --- Greedy pick by (ordered, aligned, score), earliest on ties, non-overlapping --- */
    uint32_t n_win = 0u;
    while (n_win < CKPT_PLOT_WINDOWS) {
        uint32_t best = n_cand;
        for (uint32_t c = 0u; c < n_cand; c++) {
            bool free_slot = (cand[c].score > 0);
            for (uint32_t w = 0u; w < n_win && free_slot; w++) {
                free_slot = (cand[c].t1 <= win[w].t0 || win[w].t1 <= cand[c].t0);
            }
            if (free_slot && (best == n_cand || (int)cand[c].ordered > (int)cand[best].ordered
                              || (cand[c].ordered == cand[best].ordered
                                  && ((int)cand[c].aligned > (int)cand[best].aligned
                                      || (cand[c].aligned == cand[best].aligned && cand[c].score > cand[best].score))))) {
                best = c;
            }
        }
        if (best == n_cand) {
            break;
        }

        /* Take it; never pick it again */
        win[n_win++] = cand[best];
        cand[best].score = 0;
    }
    free(cand);
    return n_win;
}

bool task_figures_ckpt(const trace_t *tr, uint32_t n_train, const ckpt_log_t *log)
{
    ckpt_window_t win[CKPT_PLOT_WINDOWS];
    uint32_t n_win = ckpt_select(tr, n_train, log, win);

    /* --- Write one block per window --- */
    FILE *fid = report_fopen(CKPT_INDEX_FILE, "# window t_start e_off e_crit e_on e_max aligned ordered");
    FILE *fen = report_fopen(CKPT_ENERGY_FILE, "# t p e_model e_always e_oracle e_never");
    FILE *fev = report_fopen(CKPT_EVENTS_FILE, "# t lane kind");
    FILE *fsp = report_fopen(CKPT_SPANS_FILE, "# t_start t_end lane state");
    bool ok = (fid != NULL && fen != NULL && fev != NULL && fsp != NULL);
    uint32_t n_aligned = 0u;
    for (uint32_t w = 0u; ok && w < n_win; w++) {
        /* Write the index line */
        fprintf(fid, "%u %.6f %.6g %.6g %.6g %.6g %d %d\n", w, win[w].t0, CKPT_E_OFF, CKPT_E_CRIT, CKPT_E_ON, CKPT_E_MAX,
                win[w].aligned ? 1 : 0, win[w].ordered ? 1 : 0);
        n_aligned += win[w].aligned ? 1u : 0u;

        /* Harvest and stored energies */
        for (uint32_t i = n_train + 1u; i < tr->n && i - n_train - 1u < log->capacity; i++) {
            if (tr->t[i] < win[w].t0 || tr->t[i] > win[w].t1) {
                continue;
            }
            const float *e = &log->e[(size_t)(i - n_train - 1u) * N_CKPT_POLICIES];
            fprintf(fen, "%.6f %.6f", tr->t[i] - win[w].t0, tr->p[i]);
            for (uint32_t l = 0u; l < N_CKPT_LANES; l++) {
                fprintf(fen, " %.6f", e[CKPT_LANE_POLICY[l]]);
            }
            fprintf(fen, "\n");
        }

        /* Events: checkpoints and completed tasks */
        fprintf(fev, "NaN NaN NaN\n");      /* keep the block non-empty */
        for (uint32_t k = 0u; k < log->n_events; k++) {
            const ckpt_event_t *ev = &log->events[k];
            uint32_t lane = ckpt_lane(ev->pol);
            bool plotted = ckpt_is_checkpoint(ev->kind) || ev->kind == CKPT_EV_DONE;
            if (plotted && lane < N_CKPT_LANES && tr->t[ev->i] >= win[w].t0 && tr->t[ev->i] <= win[w].t1) {
                fprintf(fev, "%.6f %u %u\n", tr->t[ev->i] - win[w].t0, lane, (unsigned)ev->kind);
            }
        }

        /* Device states (spans) */
        double lost[N_CKPT_LANES];
        fprintf(fsp, "NaN NaN NaN NaN\n");  /* keep the block non-empty */
        ckpt_spans(fsp, tr, n_train, log, win[w].t0, win[w].t1, lost);

        /* End the blocks (Gnuplot index) */
        fprintf(fen, "\n\n");
        fprintf(fev, "\n\n");
        fprintf(fsp, "\n\n");
    }

    /* --- Warn of a full event log, close the files --- */
    if (ok && log->n_events >= log->events_capacity) {
        fprintf(stderr, "checkpointing: event recording full (%u), later events missing from the figures\n", log->events_capacity);
    }
    if (fid != NULL) fclose(fid);
    if (fen != NULL) fclose(fen);
    if (fev != NULL) fclose(fev);
    if (fsp != NULL) fclose(fsp);
    return ok;
}

/* ---------------- Transmission ---------------- */

/* Transmission lanes: oracle, model, held. */
enum { TX_LANE_ORACLE = 0, TX_LANE_MODEL, TX_LANE_HELD, N_TX_LANES };

/* Announcement k and the model's advantage over held: extra slots served, fewer promises broken. */
typedef struct {
    uint32_t k;
    int32_t  served_gap;
    int32_t  broken_gap;
} tx_gap_t;

/* qsort: served gap desc, broken gap desc, then k asc. */
static int tx_gap_cmp(const void *a, const void *b)
{
    const tx_gap_t *x = a, *y = b;
    if (x->served_gap != y->served_gap) {
        return (x->served_gap > y->served_gap) ? -1 : 1;
    }
    if (x->broken_gap != y->broken_gap) {
        return (x->broken_gap > y->broken_gap) ? -1 : 1;
    }
    return (x->k > y->k) - (x->k < y->k);
}

bool task_figures_tx(const trace_t *tr, const tx_log_t *log)
{
    /* --- Keep announcements where the model Pareto-beats held, largest gaps first --- */
    tx_gap_t *kept = malloc((log->n_announces + 1u) * sizeof(tx_gap_t));
    uint32_t n_kept = 0u;
    for (uint32_t k = 0u; kept != NULL && k < log->n_announces; k++) {
        const tx_announce_log_t *an = &log->announces[k];
        int32_t served_gap = (int32_t)an->served_model - (int32_t)an->served_held;
        int32_t broken_gap = (int32_t)an->broken_held - (int32_t)an->broken_model;
        if (served_gap >= 0 && broken_gap >= 0 && served_gap + broken_gap > 0) {
            kept[n_kept++] = (tx_gap_t){ .k = k, .served_gap = served_gap, .broken_gap = broken_gap };
        }
    }
    if (kept != NULL) {
        qsort(kept, n_kept, sizeof(tx_gap_t), tx_gap_cmp);
    }
    n_kept = (n_kept < TX_PLOT_ANNOUNCES) ? n_kept : TX_PLOT_ANNOUNCES;

    /* --- Write one block per announcement --- */
    FILE *fid = report_fopen(TX_INDEX_FILE, "# announce t e e_off e_on e_max served_oracle served_model served_held broken_oracle broken_model broken_held");
    FILE *ftr = report_fopen(TX_TRACE_FILE, "# t p e_oracle e_model e_held");
    FILE *fsl = report_fopen(TX_SLOTS_FILE, "# start end lane outcome share");
    float *e_lane = malloc((size_t)N_TX_LANES * (tr->n + 1u) * sizeof(float));
    bool ok = (kept != NULL && fid != NULL && ftr != NULL && fsl != NULL && e_lane != NULL);
    for (uint32_t k = 0u; ok && k < n_kept; k++) {
        const tx_announce_log_t *an = &log->announces[kept[k].k];
        double t_an = tr->t[an->i];
        const tx_plan_t *plan[N_TX_LANES] = { &an->plan_oracle, &an->plan_model, &an->plan_held };

        /* Write the index line */
        fprintf(fid, "%u %.6f %.6g %.6g %.6g %.6g %u %u %u %u %u %u\n", k, t_an, an->e, TX_E_OFF, TX_E_ON, TX_E_MAX,
                an->served_oracle, an->served_model, an->served_held, an->broken_oracle, an->broken_model, an->broken_held);

        /* Replay the three lanes from the announcement */
        uint32_t n_after = tr->n - an->i - 1u, served[N_TX_LANES], broken[N_TX_LANES];
        for (uint32_t l = 0u; l < N_TX_LANES; l++) {
            tx_replay(tr, an->i, an->e, plan[l], &served[l], &broken[l], &e_lane[(size_t)l * (tr->n + 1u)], n_after);
        }

        /* Harvest from TX_PLOT_PAST before, stored energies up to the next announcement */
        for (uint32_t i = 0u; i < tr->n; i++) {
            double t = tr->t[i] - t_an;
            if (t < -TX_PLOT_PAST || t > TX_PERIOD) {
                continue;
            }
            fprintf(ftr, "%.6f %.6f", t, tr->p[i]);
            for (uint32_t l = 0u; l < N_TX_LANES; l++) {
                float e = (i < an->i) ? NAN : (i == an->i) ? an->e : e_lane[(size_t)l * (tr->n + 1u) + (i - an->i - 1u)];
                fprintf(ftr, " %.6f", e);
            }
            fprintf(ftr, "\n");
        }

        /* Committed slots: outcome (1 served, 0 broken), model path share */
        fprintf(fsl, "NaN NaN NaN NaN NaN\n");   /* keep the block non-empty */
        for (uint32_t l = 0u; l < N_TX_LANES; l++) {
            for (uint32_t s = 0u; s < plan[l]->n; s++) {
                uint32_t bit = 1u << s;
                float share = (l == TX_LANE_MODEL && an->pred_ok) ? an->share[s] : NAN;
                int outcome = (served[l] & bit) ? 1 : (broken[l] & bit) ? 0 : -1;
                float start = tx_start_time(plan[l]->start[s]);
                fprintf(fsl, "%.6f %.6f %u %d %.6f\n", start, start + TX_DURATION, l, outcome, share);
            }
        }

        /* End the blocks (Gnuplot index) */
        fprintf(ftr, "\n\n");
        fprintf(fsl, "\n\n");
    }

    free(e_lane);
    free(kept);
    if (fid != NULL) fclose(fid);
    if (ftr != NULL) fclose(ftr);
    if (fsl != NULL) fclose(fsl);
    return ok;
}

/* ---------------- Utility of the transmission ---------------- */

bool task_figures_utility(const tx_table_t *t)
{
    /* --- Utility vs lambda per policy: mean and std over the runs --- */
    FILE *f = report_fopen(TX_UTILITY_FILE, NULL);
    if (f == NULL) {
        return false;
    }
    fputs("# lambda, then mean std of every policy:", f);
    for (uint32_t pol = 0u; pol < N_TX_POLICIES; pol++) {
        fprintf(f, " %s", tx_policy_name(pol));
    }
    fputc('\n', f);
    for (uint32_t s = 0u; s <= TX_UTIL_STEPS; s++) {
        fprintf(f, "%.4f", (double)TX_UTIL_LAMBDA_MAX * s / TX_UTIL_STEPS);
        for (uint32_t pol = 0u; pol < N_TX_POLICIES; pol++) {
            fprintf(f, " %.4f %.4f", run_stat_mean(&t->util[pol][s]), run_stat_std(&t->util[pol][s]));
        }
        fprintf(f, "\n");
    }

    /* --- Model's best lambda interval (lo -1: never; hi -1: unbounded) --- */
    tx_utility_t u;
    tx_utility(t, &u);
    fprintf(f, "\n\n# lo hi: lambda where the model has the highest utility but the oracle's (lo -1: never; hi -1: unbounded)\n");
    if (u.lo > u.hi) {
        fprintf(f, "-1 -1\n");
    } else {
        fprintf(f, "%.4f %.4f\n", u.lo, isinf(u.hi) ? -1.0 : u.hi);
    }
    fclose(f);
    return true;
}
