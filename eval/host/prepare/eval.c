/* ============================================================
 * eval.c - Evaluation of the predictions
 * ============================================================ */

#define _POSIX_C_SOURCE 199309L     /* clock_gettime */

#include <stdio.h>
#include <string.h>
#include <math.h>
#include <time.h>

#include "config_prepare.h"
#include "eval.h"
#include "snapshot.h"
#include "baselines_fit.h"
#include "report.h"
#include "export.h"
#include "model_runtime.h"

_Static_assert(N_HORIZONS > 0u && N_HORIZONS <= BASE_MAX_HORIZONS && N_HORIZONS <= RUNTIME_MAX_HORIZONS, "N_HORIZONS must be in [1, BASE_MAX_HORIZONS] and <= RUNTIME_MAX_HORIZONS (config_prepare.h, config_shared.h, config_host.h)");

_Static_assert(DEFAULT_RUNS >= 1u, "DEFAULT_RUNS: one run at least (config_shared.h)");

_Static_assert(VS_LEVELS > 0u && VS_LEVELS <= RUNTIME_MAX_LEVELS, "VS_LEVELS must be in [1, RUNTIME_MAX_LEVELS] (config_prepare.h, config_host.h)");

/* A snapshot stays in its block: past within the warm-up, fan within the grid */
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpedantic"     /* floating constants in a static assertion */
_Static_assert(SNAP_PAST <= SPLIT_WARMUP && SNAP_HORIZON_MAX <= N_HORIZONS * EVAL_HORIZON_STEP,
               "SNAP_PAST <= SPLIT_WARMUP, SNAP_HORIZON_MAX <= N_HORIZONS * EVAL_HORIZON_STEP (config_prepare.h, config_host.h)");
#pragma GCC diagnostic pop

/* Evaluation table columns, in eval_col_t order. */
static const report_col_t EVAL_COLS[N_EVAL_COLS] = {
    { "cover %",    "%.2f", "%.2f", 13, false },
    { "sharp %",    "%.1f", "%.1f", 13, false },
    { "PL",         "%.4g", "%.2g", 18, false },
    { "PL skill %", "%.1f", "%.1f", 13, true  },
    { "VS",         "%.4g", "%.2g", 18, false },
    { "VS skill %", "%.1f", "%.1f", 13, false },
};

/* Methods table columns: on-device memory, host time per prediction. */
enum { METHOD_COL_STATIC = 0, METHOD_COL_RAM, METHOD_COL_TIME, N_METHOD_COLS };
static const report_col_t METHOD_COLS[N_METHOD_COLS] = {
    { "static (B)", "%.0f", "%.0f", 10, false },
    { "RAM (B)",    "%.0f", "%.0f",  8, false },
    { "time (us)",  "%.2f", "%.2f", 15, false },
};

static float            HORIZONS[N_HORIZONS];  /* evaluation grid */
static float            VS_DRAW_LEVELS[VS_LEVELS];  /* comonotone draw levels */
static model_runtime_t  runtime;
static baselines_t      baselines;             /* fitted at the evaluation grid */
static snapshot_store_t snapshots;

/* Fill the horizon grid and the comonotone draw levels. */
static void eval_grid(void)
{
    for (uint32_t h = 0u; h < N_HORIZONS; h++) {
        HORIZONS[h] = (float)(h + 1u) * EVAL_HORIZON_STEP;
    }
    for (uint32_t m = 0u; m < VS_LEVELS; m++) {
        VS_DRAW_LEVELS[m] = ((float)m + 0.5f) / (float)VS_LEVELS;
    }
}

/* Time of a clock (s); CLOCK_THREAD_CPUTIME_ID excludes time waiting for a core. */
static double clock_s(clockid_t clock)
{
    struct timespec ts;
    (void)clock_gettime(clock, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

/* Samples between two evaluations (EVAL_PERIOD), at least one. */
static uint32_t eval_step(const trace_t *tr)
{
    uint32_t step = (uint32_t)lround(EVAL_PERIOD / trace_period(tr));
    return (step > 0u) ? step : 1u;
}

/* Score the model's last prediction at horizon h into m. Return the normalised pinball loss, negative without quantiles. */
static float score_model(eval_metrics_t *m, uint32_t h, float p_true, float p_range)
{
    const float *V_q = model_runtime_V(&runtime, h);
    if (V_q == NULL) {
        return -1.0f;
    }
    intervals_t iv;
    intervals_from_quantiles(&iv, V_q);
    return metric_score(m, &iv, p_true, p_range);
}

/* Feed test sample i as the sensor delivers it (*p: NAN if not delivered, --robust only); the runtime restarts with seed at each block.
 * Return true at an evaluation instant (every step samples in the block, once warm, sample delivered), with the context in ctx. */
static bool eval_feed(const trace_t *tr, const viscum_model_t *model, uint32_t step, uint32_t seed, uint32_t i, float *p, viscum_pred_ctx_t *ctx)
{
    if (!model_runtime_feed(&runtime, model, tr, i, seed, p)) {
        return false;
    }
    return !isnan(*p) && (i - trace_block_first(tr, i)) % step == 0u && trace_block_warm(tr, i) && viscum_runtime_build_ctx(&runtime.rt, ctx);
}

/* Model prediction over the whole grid; return its duration on clock (s). */
static double eval_predict_model(const viscum_pred_ctx_t *ctx, clockid_t clock)
{
    double t0 = clock_s(clock);
    (void)model_runtime_predict(&runtime, ctx, HORIZONS, N_HORIZONS, EVAL_LEVEL_VALUES, EVAL_LEVELS);
    return clock_s(clock) - t0;
}

/* x^VS_POWER (x >= 0); sqrtf for 0.5, much cheaper than powf. */
static inline float vs_pow(float x)
{
    return (VS_POWER == 0.5f) ? sqrtf(x) : powf(x, VS_POWER);
}

/* Variogram score of draws X[h * n_draws + s] against truths y, gaps divided by scale: weighted mean over a < b of (|y_b - y_a|^p - mean_s |X_b,s - X_a,s|^p)^2.
 * NAN in X: the draw stops before h. Lower is better. */
static float variogram_score(const float *X, uint32_t n_draws, const float *y, float scale)
{
    float sum = 0.0f, w_sum = 0.0f;
    for (uint32_t b = 1u; b < N_HORIZONS; b++) {
        for (uint32_t a = 0u; a < b; a++) {
            /* Mean gap over the draws reaching b (they reach a too) */
            float e = 0.0f;
            uint32_t n = 0u;
            for (uint32_t s = 0u; s < n_draws; s++) {
                float xb = X[b * n_draws + s];
                if (!isnan(xb)) {
                    e += vs_pow(fabsf(xb - X[a * n_draws + s]) / scale);
                    n++;
                }
            }
            if (n == 0u) {
                continue;
            }

            float d = vs_pow(fabsf(y[b] - y[a]) / scale) - e / (float)n;
            float w = VS_INVERSE_LAG ? 1.0f / (float)(b - a) : 1.0f;
            sum += w * d * d;
            w_sum += w;
        }
    }
    return (w_sum > 0.0f) ? sum / w_sum : 0.0f;
}

/* Variogram score of every method at one instant (all horizons scored), into vs[N_METHODS] (NAN if the model cannot predict) and summed in res.
 * Draws are comonotone: one level for every horizon.
 * Not timed; overwrites the model runtime's quantiles. */
static void eval_variogram(eval_result_t *res, const viscum_pred_ctx_t *ctx, const baseline_context_t *base_ctx, const float *y, float p_range, float *vs)
{
    static float V_draws[N_HORIZONS * VS_LEVELS];

    /* --- Model --- */
    for (uint32_t m = 0u; m < N_METHODS; m++) {
        vs[m] = NAN;
    }
    if (!model_runtime_predict(&runtime, ctx, HORIZONS, N_HORIZONS, VS_DRAW_LEVELS, VS_LEVELS)) {
        return;
    }
    for (uint32_t h = 0u; h < N_HORIZONS; h++) {
        const float *q = model_runtime_V(&runtime, h);
        for (uint32_t m = 0u; m < VS_LEVELS; m++) {
            V_draws[h * VS_LEVELS + m] = (q != NULL) ? q[m] : NAN;
        }
    }
    vs[METHOD_MODEL] = variogram_score(V_draws, VS_LEVELS, y, p_range);
    res->vs[METHOD_MODEL] += vs[METHOD_MODEL];

    /* --- Baselines --- */
    for (uint32_t id = 0u; id < N_BASELINES; id++) {
        for (uint32_t h = 0u; h < N_HORIZONS; h++) {
            baseline_quantiles(&baselines, base_ctx, (baseline_id_t)id, h, HORIZONS[h], VS_DRAW_LEVELS, VS_LEVELS, &V_draws[h * VS_LEVELS], NULL);
        }
        vs[1u + id] = variogram_score(V_draws, VS_LEVELS, y, p_range);
        res->vs[1u + id] += vs[1u + id];
    }
    res->n_vs++;
}

/* Score every method at horizon h, adding the normalised PL to scores[N_METHODS]; truth in *p_true_out.
 * False if not scorable. */
static bool eval_horizon(eval_result_t *res, const trace_t *tr, const baseline_context_t *base_ctx, uint32_t i, uint32_t h, float p_range, float *scores, float *p_true_out)
{
    intervals_t iv;
    float V_q[EVAL_LEVELS], A_q[EVAL_LEVELS];
    float horizon = HORIZONS[h];

    /* --- Model --- */
    float p_true, acc_true;
    if (!trace_truth(tr, i, horizon, &p_true, &acc_true)) {
        return false;
    }
    *p_true_out = p_true;
    float pl = score_model(&res->metrics[METHOD_MODEL][h], h, p_true, p_range);
    if (pl < 0.0f) {
        return false;
    }
    scores[METHOD_MODEL] += pl;

    /* --- Baselines (timed; A_q unscored but computed, as the model does) --- */
    for (uint32_t id = 0u; id < N_BASELINES; id++) {
        uint32_t m = 1u + id;
        double t0 = clock_s(CLOCK_MONOTONIC);
        baseline_quantiles(&baselines, base_ctx, (baseline_id_t)id, h, horizon, EVAL_LEVEL_VALUES, EVAL_LEVELS, V_q, A_q);
        res->time_s[m] += clock_s(CLOCK_MONOTONIC) - t0;
        res->n_pred[m]++;
        intervals_from_quantiles(&iv, V_q);
        scores[m] += metric_score(&res->metrics[m][h], &iv, p_true, p_range);
    }
    return true;
}

/* Short description of baseline id's fitted parameters. */
static void baseline_params(const baselines_t *b, baseline_id_t id, char *buf, uint32_t size)
{
    switch (id) {
    case BASE_AR:
        (void)snprintf(buf, size, "order %u (BIC), mean %.2f (per %.3g s)", b->ar_order, (double)b->ar_mean, (double)b->period);
        break;
    case BASE_EWMA:
        (void)snprintf(buf, size, "tau %.3g s, alpha %.3g (per %.3g s)", (double)b->ewma_tau, (double)b->ewma_alpha, (double)b->period);
        break;
    case BASE_MLP:
        (void)snprintf(buf, size, "%u-%u-%u-%u tanh, %u weights, window %u x %.3g s", NN_INPUTS, b->nn->hidden, b->nn->hidden, NN_OUTPUTS,
                       NN_WEIGHTS(b->nn->hidden), NN_BLOCKS, (double)((float)b->nn->block_samples * b->period));
        break;
    default:
        (void)snprintf(buf, size, "-");
        break;
    }
}

/* Describe the methods: on-device memory and parameters. */
static void eval_describe(eval_result_t *res, const viscum_model_t *model, const baselines_t *device_baselines)
{
    res->mem_static[METHOD_MODEL] = viscum_model_memory(model);
    res->mem_ram[METHOD_MODEL]    = viscum_runtime_memory(&runtime.rt) + (uint32_t)VISCUM_PRED_SCRATCH_BYTES(model->pred.cfg.n_samples, model->regimes.n_exemplars);
    (void)snprintf(res->params[METHOD_MODEL], sizeof(res->params[0]), "%u regimes, %u n-grams (order %u), %u samples", model->regimes.n_regimes, viscum_pred_count_ngrams(&model->pred), (unsigned)model->pred.cfg.hist_order, model->pred.cfg.n_samples);
    for (uint32_t id = 0u; id < N_BASELINES; id++) {
        baseline_memory(device_baselines, (baseline_id_t)id, &res->mem_static[1u + id], &res->mem_ram[1u + id]);
        baseline_params(device_baselines, (baseline_id_t)id, res->params[1u + id], sizeof(res->params[0]));
    }
}

/* One run of every method on the test part into res; snap: offer snapshots. */
static void eval_pass(const trace_t *tr, uint32_t n_train, const viscum_model_t *model, uint32_t seed, bool snap, eval_result_t *res)
{
    const float p_range = metric_range(model->pred.p_min, model->pred.p_max);
    const uint32_t step = eval_step(tr);
    baseline_context_t base_ctx;

    (void)memset(res->metrics, 0, sizeof(res->metrics));
    (void)memset(res->vs, 0, sizeof(res->vs));
    (void)memset(res->time_s, 0, sizeof(res->time_s));
    (void)memset(res->n_pred, 0, sizeof(res->n_pred));
    res->n_vs = 0u;

    for (uint32_t i = n_train; i < tr->n; i++) {
        /* Baselines cold at each block (its first sample is always delivered) */
        if (trace_block_first(tr, i) == i) {
            baseline_context_fresh(&base_ctx, tr->p[i]);
            if (snap) {
                baseline_context_fresh(&snapshots.base_ctx, tr->p[i]);
            }
        }

        float p;
        viscum_pred_ctx_t ctx;
        bool due = eval_feed(tr, model, step, seed, i, &p, &ctx);
        baseline_context_update(&base_ctx, &baselines, p);
        if (snap) {
            baseline_context_update(&snapshots.base_ctx, &snapshots.base, p);
        }
        if (!due) {
            continue;
        }

        /* Score every horizon; the model predicts all in one call (time shared) */
        float scores[N_METHODS] = {0.0f};
        float y[N_HORIZONS];
        uint32_t n_scored = 0u;
        res->time_s[METHOD_MODEL] += eval_predict_model(&ctx, CLOCK_MONOTONIC);
        res->n_pred[METHOD_MODEL] += N_HORIZONS;
        for (uint32_t h = 0u; h < N_HORIZONS; h++) {
            n_scored += eval_horizon(res, tr, &base_ctx, i, h, p_range, scores, &y[h]) ? 1u : 0u;
        }

        /* VS and snapshot only with every horizon scored (fan inside the block) */
        if (n_scored == N_HORIZONS) {
            float vs[N_METHODS];
            eval_variogram(res, &ctx, &base_ctx, y, p_range, vs);
            for (uint32_t m = 0u; m < N_METHODS; m++) {
                scores[m] /= (float)n_scored;
            }
            if (snap) {
                snapshot_offer(&snapshots, tr, &runtime.rt, &ctx, i, scores, vs);
            }
        }
    }
}

/* Add the current run to the per-run statistics: per horizon and grid average (horizons without model or persistence prediction skipped; skills from the sums).
 * False if no horizon was scored. */
static bool eval_accumulate(eval_result_t *res)
{
    /* --- Per horizon, and sums over the horizons --- */
    double sum[N_METHODS][EVAL_COL_SKILL];
    (void)memset(sum, 0, sizeof(sum));
    uint32_t n_h = 0u;
    for (uint32_t h = 0u; h < N_HORIZONS; h++) {
        const eval_metrics_t *pers = &res->metrics[METHOD_PERSIST][h];
        if (res->metrics[METHOD_MODEL][h].n_eval == 0u || pers->n_eval == 0u) {
            continue;  /* no model or reference prediction */
        }
        n_h++;
        mean_metrics_t ref = metric_means(pers);
        for (uint32_t m = 0u; m < N_METHODS; m++) {
            mean_metrics_t mm = metric_means(&res->metrics[m][h]);
            run_stat_t *st = res->horizon[h][m];
            run_stat_add(&st[EVAL_COL_COVER], mm.cover);
            run_stat_add(&st[EVAL_COL_SHARP], mm.sharp);
            run_stat_add(&st[EVAL_COL_PL], mm.pl);
            run_stat_add(&st[EVAL_COL_SKILL], metric_skill(mm.pl, ref.pl));
            sum[m][EVAL_COL_COVER] += mm.cover;
            sum[m][EVAL_COL_SHARP] += mm.sharp;
            sum[m][EVAL_COL_PL]    += mm.pl;
        }
    }
    if (n_h == 0u) {
        fprintf(stderr, "evaluation: no horizon scored\n");
        return false;
    }

    /* --- Grid averages, VS, time per prediction --- */
    for (uint32_t m = 0u; m < N_METHODS; m++) {
        run_stat_t *st = res->table[m];
        run_stat_add(&st[EVAL_COL_COVER], sum[m][EVAL_COL_COVER] / (double)n_h);
        run_stat_add(&st[EVAL_COL_SHARP], sum[m][EVAL_COL_SHARP] / (double)n_h);
        run_stat_add(&st[EVAL_COL_PL], sum[m][EVAL_COL_PL] / (double)n_h);
        run_stat_add(&st[EVAL_COL_SKILL], metric_skill((float)sum[m][EVAL_COL_PL], (float)sum[METHOD_PERSIST][EVAL_COL_PL]));
        run_stat_add(&st[EVAL_COL_VS], (res->n_vs > 0u) ? res->vs[m] / (double)res->n_vs : NAN);
        run_stat_add(&st[EVAL_COL_VS_SKILL], (res->n_vs > 0u) ? metric_skill((float)res->vs[m], (float)res->vs[METHOD_PERSIST]) : NAN);
        run_stat_add(&res->time_us[m], (res->n_pred[m] > 0u) ? 1e6 * res->time_s[m] / (double)res->n_pred[m] : NAN);
    }
    return true;
}

bool eval_run(const trace_t *tr, uint32_t n_train, const viscum_model_t *model, const baseline_nn_t *nn, const baselines_t *device_baselines, uint32_t n_runs, bool snap, eval_result_t *res)
{
    /* --- Every evaluation instant must be a read sample (--sample-rate) --- */
    if (tr->read_step > 1u && eval_step(tr) % tr->read_step != 0u) {
        fprintf(stderr, "--sample-rate: one sample in %u read, not a divisor of the %u samples between two evaluations (EVAL_PERIOD)\n",
                tr->read_step, eval_step(tr));
        return false;
    }

    /* --- Fit the baselines on the grid, init the runtime and snapshots --- */
    eval_grid();
    if (!baselines_fit(&baselines, tr, n_train, HORIZONS, N_HORIZONS, nn) || !model_runtime_init(&runtime, model, tr, RNG_SEED) ||
        (snap && !snapshot_reset(&snapshots, tr, n_train, tr->t[n_train], nn))) {
        return false;
    }

    (void)memset(res, 0, sizeof(*res));
    eval_describe(res, model, device_baselines);
    res->n_runs = n_runs;

    /* --- n_runs runs; snapshots from the first --- */
    for (uint32_t k = 0u; k < n_runs; k++) {
        eval_pass(tr, n_train, model, RUN_SEED(k), snap && k == 0u, res);
        if (!eval_accumulate(res)) {
            return false;
        }
    }

    /* --- Snapshots replayed with the first run's seed --- */
    return !snap || (model_runtime_init(&runtime, model, tr, RUN_SEED(0u)) && snapshot_export(&snapshots, tr, &runtime));
}

bool eval_report(const eval_result_t *res)
{
    FILE *fm = report_fopen(export_path(METRICS_FILE), "# horizon method cover sharp pl skill cover_std sharp_std pl_std skill_std");
    FILE *fv = report_fopen(export_path(VS_FILE), "# method vs skill vs_std skill_std");
    if (fm == NULL || fv == NULL) {
        if (fm != NULL) fclose(fm);
        if (fv != NULL) fclose(fv);
        return false;
    }

    /* --- Methods table --- */
    report_printf("\nmethods\n");
    report_table_header("method", METHOD_COLS, N_METHOD_COLS, NULL, "parameters");
    for (uint32_t m = 0u; m < N_METHODS; m++) {
        run_stat_t st[N_METHOD_COLS] = {{0}};
        run_stat_add(&st[METHOD_COL_STATIC], res->mem_static[m]);
        run_stat_add(&st[METHOD_COL_RAM], res->mem_ram[m]);
        st[METHOD_COL_TIME] = res->time_us[m];
        report_table_row(method_name(m), METHOD_COLS, st, N_METHOD_COLS, res->params[m]);
    }

    /* --- metrics.csv: per horizon and method, means then stds --- */
    for (uint32_t h = 0u; h < N_HORIZONS; h++) {
        if (res->horizon[h][METHOD_MODEL][EVAL_COL_PL].n == 0u) {
            continue;  /* scored in no run */
        }
        for (uint32_t m = 0u; m < N_METHODS; m++) {
            const run_stat_t *st = res->horizon[h][m];
            fprintf(fm, "%.3f %s %.3f %.3f %.6f %.3f %.3f %.3f %.6f %.3f\n", HORIZONS[h], method_name(m),
                    run_stat_mean(&st[EVAL_COL_COVER]), run_stat_mean(&st[EVAL_COL_SHARP]), run_stat_mean(&st[EVAL_COL_PL]), run_stat_mean(&st[EVAL_COL_SKILL]),
                    run_stat_std(&st[EVAL_COL_COVER]), run_stat_std(&st[EVAL_COL_SHARP]), run_stat_std(&st[EVAL_COL_PL]), run_stat_std(&st[EVAL_COL_SKILL]));
        }
    }
    fclose(fm);

    /* --- Evaluation table and vs.csv --- */
    report_printf("\nevaluation\n");
    report_table_header("method", EVAL_COLS, N_EVAL_COLS, NULL, NULL);
    for (uint32_t m = 0u; m < N_METHODS; m++) {
        const run_stat_t *st = res->table[m];
        fprintf(fv, "%s %.6f %.3f %.6f %.3f\n", method_name(m), run_stat_mean(&st[EVAL_COL_VS]), run_stat_mean(&st[EVAL_COL_VS_SKILL]),
                run_stat_std(&st[EVAL_COL_VS]), run_stat_std(&st[EVAL_COL_VS_SKILL]));
        report_table_row(method_name(m), EVAL_COLS, st, N_EVAL_COLS, NULL);
    }
    fclose(fv);
    return true;
}

void eval_robust_report(const eval_result_t *res)
{
    static const struct { const char *name; eval_col_t col; } COLS[] = {
        { "pl", EVAL_COL_PL }, { "skill", EVAL_COL_SKILL }, { "vs", EVAL_COL_VS }, { "vs_skill", EVAL_COL_VS_SKILL },
        { "cover", EVAL_COL_COVER }, { "sharp", EVAL_COL_SHARP },
    };
    for (uint32_t m = 0u; m < N_METHODS; m++) {
        printf("robust: method=%s", method_name(m));
        for (uint32_t c = 0u; c < ARRAY_LEN(COLS); c++) {
            const run_stat_t *st = &res->table[m][COLS[c].col];
            printf(" %s=%.6g %s_std=%.6g", COLS[c].name, run_stat_mean(st), COLS[c].name, run_stat_std(st));
        }
        printf("\n");
    }
}

bool eval_tune(const trace_t *tr, uint32_t n_train, const viscum_model_t *model, float *pl, double *cost)
{
    static eval_metrics_t metrics[N_HORIZONS];
    const float p_range = metric_range(model->pred.p_min, model->pred.p_max);
    const uint32_t step = eval_step(tr);
    eval_grid();
    if (!model_runtime_init(&runtime, model, tr, RNG_SEED)) {
        return false;
    }
    (void)memset(metrics, 0, sizeof(metrics));
    uint32_t n_pred = 0u;
    double cpu_s = 0.0;

    /* --- Model alone, same instants and scores as eval_run, CPU time --- */
    for (uint32_t i = n_train; i < tr->n; i++) {
        float p;
        viscum_pred_ctx_t ctx;
        if (!eval_feed(tr, model, step, RNG_SEED, i, &p, &ctx)) {
            continue;
        }
        cpu_s += eval_predict_model(&ctx, CLOCK_THREAD_CPUTIME_ID);
        n_pred++;
        for (uint32_t h = 0u; h < N_HORIZONS; h++) {
            float p_true, acc_true;
            if (trace_truth(tr, i, HORIZONS[h], &p_true, &acc_true)) {
                (void)score_model(&metrics[h], h, p_true, p_range);
            }
        }
    }

    *cost = (n_pred > 0u) ? 1e6 * cpu_s / (double)n_pred : 0.0;  /* us */

    *pl = 0.0f;
    for (uint32_t h = 0u; h < N_HORIZONS; h++) {
        if (metrics[h].n_eval == 0u) {
            fprintf(stderr, "tune: no prediction scored at horizon %g s\n", (double)HORIZONS[h]);
            return false;
        }
        *pl += metric_means(&metrics[h]).pl;   /* already normalised */
    }
    *pl /= (float)N_HORIZONS;
    return true;
}
