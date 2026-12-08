/* ============================================================
 * export.c - Export folder, training figures, device export
 * ============================================================ */

#include <math.h>

#include "config_prepare.h"
#include "export.h"
#include "report.h"
#include "viscum_training.h"
#include "viscum_export.h"

/* ---------------- Folder of the exports ---------------- */

static char export_dir[EXPORT_PATH_LEN];    /* ends with '/' */

bool export_open_dir(train_ablation_t ablation)
{
    /* --- prepare/ or prepare-<ablation>/ --- */
    int len = (ablation == ABLATION_NONE)
        ? snprintf(export_dir, sizeof(export_dir), "%s/", PREPARE_DIR)
        : snprintf(export_dir, sizeof(export_dir), "%s-%s/", PREPARE_DIR, train_ablation_name(ablation));
    if (len < 0 || (size_t)len + SNAP_PATH_LEN > sizeof(export_dir)) {
        fprintf(stderr, "folder of the exports too long\n");
        return false;
    }

    /* --- Create it, parents first; DEVICE_DIR only without ablation --- */
    static const char *const SUBS[] = { TRAINING_DIR, EVAL_DIR, SNAP_DIR };
    static char sub[ARRAY_LEN(SUBS)][EXPORT_PATH_LEN];
    for (uint32_t k = 0u; k < ARRAY_LEN(SUBS); k++) {
        (void)snprintf(sub[k], sizeof(sub[k]), "%s%s", export_dir, SUBS[k]);
    }
    const char *const dirs[] = { OUT_DIR, ENV_OUT_DIR, export_dir, sub[0], sub[1], sub[2], DEVICE_DIR };
    return report_mkdirs(dirs, (ablation == ABLATION_NONE) ? ARRAY_LEN(dirs) : ARRAY_LEN(dirs) - 1u);
}

const char *export_path(const char *rel)
{
    static char path[EXPORT_PATH_LEN];
    (void)snprintf(path, sizeof(path), "%s%s", export_dir, rel);
    return path;
}

/* ---------------- Training (Gnuplot) ---------------- */

void export_motif(FILE *f, double t_start, const viscum_motif_t *m, unsigned label)
{
    for (uint32_t k = 0u; k < VISCUM_MOTIF_POINTS; k++) {
        fprintf(f, "%.6f %.6f %u\n", t_start + m->duration * (double)k / (VISCUM_MOTIF_POINTS - 1u), m->shape[k], label);
    }
    fprintf(f, "\n");
}

/* Write the raw training points (trace.csv). */
static bool export_trace(const trace_t *tr, uint32_t n_train)
{
    FILE *f = report_fopen(export_path(TRACE_FILE), "# t p");
    if (f == NULL) {
        return false;
    }
    for (uint32_t i = 0u; i < n_train; i++) {
        float t, p;
        if (trace_read(tr, i, &t, &p)) {
            fprintf(f, "%.6f %.6f\n", t, p);
        }
    }
    fclose(f);
    return true;
}

/* Write every training motif as a polyline (reconstruction.csv). */
static bool export_reconstruction(const trace_t *tr, const train_result_t *res)
{
    FILE *f = report_fopen(export_path(RECONSTRUCTION_FILE), "# t p regime");
    if (f == NULL) {
        return false;
    }
    for (uint32_t i = 0u; i < res->n_motifs; i++) {
        export_motif(f, tr->t[res->starts[i]], &res->motifs[i], res->labels[i]);
    }
    fclose(f);
    return true;
}

/* Find the training motif of every exemplar of regime c: the unmatched member nearest to the decoded exemplar, in quantisation steps (its source is within half a step; two exemplars may decode alike).
 * Set weight[i] (zeroed by the caller) to the exemplar weight. */
static void match_exemplars(const viscum_regime_set_t *rs, uint32_t c, const train_result_t *res, uint32_t *weight)
{
    const viscum_regime_t *r = &rs->regimes[c];
    uint8_t label = (uint8_t)(c + 1u);
    float inv_dur = (rs->dur_step > 0.0f) ? 1.0f / rs->dur_step : 1.0f;
    float inv_shape = (rs->shape_step > 0.0f) ? 1.0f / rs->shape_step : 1.0f;

    for (uint32_t j = r->ex_first; j < (uint32_t)r->ex_first + r->ex_count; j++) {
        viscum_motif_t ex;
        viscum_regime_exemplar(rs, j, &ex);
        float best = INFINITY;
        uint32_t best_i = 0u;
        for (uint32_t i = 0u; i < res->n_motifs; i++) {
            const viscum_motif_t *m = &res->motifs[i];
            if (res->labels[i] != label || weight[i] > 0u) {
                continue;
            }
            float dd = (m->duration - ex.duration) * inv_dur;
            float d2 = dd * dd;
            for (uint32_t k = 0u; k < VISCUM_MOTIF_POINTS; k++) {
                float dk = (m->shape[k] - m->shape[0] - ex.shape[k]) * inv_shape;
                d2 += dk * dk;
            }
            if (d2 < best) {
                best = d2;
                best_i = i;
            }
        }
        if (best < INFINITY) {
            weight[best_i] = rs->exemplars[j].weight;
        }
    }
}

/* Write the regime figures, one Gnuplot index block per regime, values relative to the motif start:
 *  - regimes.csv: member polylines, column 4 = exemplar weight (0: none),
 *  - regime_envelopes.csv: min/max of the motifs still running, over ENVELOPE_STEPS up to the longest one,
 *  - regime_stats.csv: motifs, median duration, share of training time. */
static bool export_regimes(const viscum_model_t *model, const train_result_t *res)
{
    static float durations[TRAIN_MOTIF_CAPACITY];
    static uint32_t ex_weight[TRAIN_MOTIF_CAPACITY];   /* 0 if not an exemplar */

    /* --- Open the files, total duration, match the exemplars --- */
    FILE *fm = report_fopen(export_path(REGIMES_FILE), "# tau p regime weight");
    FILE *fe = report_fopen(export_path(REGIME_ENVELOPES_FILE), "# tau p_min p_max regime");
    FILE *fs = report_fopen(export_path(REGIME_STATS_FILE), "# regime motifs median_duration time_share");
    bool ok = (fm != NULL && fe != NULL && fs != NULL);

    double total_time = 0.0;
    for (uint32_t i = 0u; ok && i < res->n_motifs; i++) {
        total_time += res->motifs[i].duration;
        ex_weight[i] = 0u;
    }
    for (uint32_t c = 0u; ok && c < model->regimes.n_regimes; c++) {
        match_exemplars(&model->regimes, c, res, ex_weight);
    }

    for (uint32_t c = 0u; ok && c < model->regimes.n_regimes; c++) {
        uint8_t label = (uint8_t)(c + 1u);   /* label 0: none */

        /* Members, durations sorted */
        uint32_t n = 0u;
        double regime_time = 0.0;
        for (uint32_t i = 0u; i < res->n_motifs; i++) {
            const viscum_motif_t *m = &res->motifs[i];
            if (res->labels[i] != label) {
                continue;
            }
            for (uint32_t k = 0u; k < VISCUM_MOTIF_POINTS; k++) {
                fprintf(fm, "%.6f %.6f %u %u\n", m->duration * (double)k / (VISCUM_MOTIF_POINTS - 1u), m->shape[k] - m->shape[0], (unsigned)label, ex_weight[i]);
            }
            fprintf(fm, "\n");
            durations[n++] = m->duration;
            regime_time += m->duration;
        }
        viscum_sort(durations, n);
        float d_max = (n > 0u) ? durations[n - 1u] : 0.0f;

        /* Envelope of the motifs still running */
        for (uint32_t s = 0u; n > 0u && s <= ENVELOPE_STEPS; s++) {
            float tau = d_max * (float)s / (float)ENVELOPE_STEPS;
            float lo = INFINITY, hi = -INFINITY;
            for (uint32_t i = 0u; i < res->n_motifs; i++) {
                const viscum_motif_t *m = &res->motifs[i];
                if (res->labels[i] == label && m->duration >= tau) {
                    float v = viscum_motif_value(m, tau) - m->shape[0];
                    lo = fminf(lo, v);
                    hi = fmaxf(hi, v);
                }
            }
            fprintf(fe, "%.6f %.6f %.6f %u\n", tau, lo, hi, (unsigned)label);
        }

        /* Statistics, block separators */
        fprintf(fs, "%u %u %.6f %.6f\n", (unsigned)label, n, (n > 0u) ? durations[n / 2u] : 0.0f, (total_time > 0.0) ? regime_time / total_time : 0.0);
        fprintf(fm, "\n");
        fprintf(fe, "\n\n");
    }

    if (fm != NULL) fclose(fm);
    if (fe != NULL) fclose(fe);
    if (fs != NULL) fclose(fs);
    return ok;
}

bool export_training(const trace_t *tr, uint32_t n_train, const viscum_model_t *model, const train_result_t *res)
{
    return export_trace(tr, n_train) && export_reconstruction(tr, res) && export_regimes(model, res);
}

/* ---------------- Device export: C literals ---------------- */

/* Exact float literal: hexadecimal, or INFINITY / NAN. */
static void emit_float(FILE *f, float x)
{
    if (isnan(x)) {
        fputs("NAN", f);
    } else if (isinf(x)) {
        fputs((x > 0.0f) ? "INFINITY" : "-INFINITY", f);
    } else {
        fprintf(f, "%af", (double)x);
    }
}

/* Write a float array initialiser {x0, x1, ...}. */
static void emit_floats(FILE *f, const float *x, uint32_t n)
{
    fputc('{', f);
    for (uint32_t k = 0u; k < n; k++) {
        fputs((k > 0u) ? ", " : "", f);
        emit_float(f, x[k]);
    }
    fputc('}', f);
}

/* Open a generated file, write its header. */
static FILE *device_open(const char *path, const char *what)
{
    return report_fopen(path, "/* %s - generated by prepare, do not edit. */\n", what);
}

/* Emit a compile-time check of a size the data depends on, defined in source. */
static void emit_size_check(FILE *f, const char *name, uint32_t value, const char *op, const char *source)
{
    fprintf(f, "#if !(%s %s %uu)\n#error \"%s must be %s %u (%s)\"\n#endif\n", name, op, value, name, op, value, source);
}

/* Write one float field ".name = x," at indent. */
static void emit_field(FILE *f, const char *indent, const char *name, float x)
{
    fprintf(f, "%s.%s = ", indent, name);
    emit_float(f, x);
    fputs(",\n", f);
}

/* ---------------- Model ---------------- */

/* Write viscum_data.c (trained model) and viscum_model_flags.cmake (library sizes) with the library's export (viscum_export.h). */
static bool export_model(const viscum_model_t *model)
{
    /* --- viscum_data.c --- */
    FILE *f = fopen(DEVICE_MODEL_FILE, "w");
    if (f == NULL) {
        fprintf(stderr, "cannot open %s\n", DEVICE_MODEL_FILE);
        return false;
    }
    bool ok = viscum_export_model_c(f, model, "viscum_model", "viscum_data.h");
    ok = (fclose(f) == 0) && ok;

    /* --- viscum_model_flags.cmake --- */
    f = report_fopen(DEVICE_FLAGS_FILE, "# Library sizes and environment of the exported model - generated by prepare, do not edit.");
    if (f == NULL) {
        return false;
    }
    fputs("set(VISCUM_MODEL_DEFINITIONS\n", f);
    ok = viscum_export_definitions(f, model, "    ", "\n") && ok;
    fputs(")\n", f);
    fprintf(f, "set(VISCUM_ENV %s)  # energy environment (eval/shared/environment.cmake)\n", ENV_NAME);
    return (fclose(f) == 0) && ok;
}

/* ---------------- Replayed trace ---------------- */

/* Write replay_data.c: samples [first, first + n). */
static bool export_replay(const trace_t *tr, uint32_t first, uint32_t n)
{
    FILE *f = device_open(DEVICE_REPLAY_FILE, "replay_data.c - replayed trace");
    if (f == NULL) {
        return false;
    }
    fprintf(f, "#include \"replay_data.h\"\n\nstatic const viscum_sample_t samples[%uu] = {\n", n);
    for (uint32_t i = 0u; i < n; i++) {
        float t, p;
        (void)trace_read(tr, first + i, &t, &p);
        fputs("    {", f);
        emit_float(f, t);
        fputs(", ", f);
        emit_float(f, p);
        fputs("},\n", f);
    }
    fputs("};\n\nconst replay_t replay_data = { .n_samples = sizeof(samples) / sizeof(samples[0]), .samples = samples };\n", f);
    return fclose(f) == 0;
}

/* ---------------- Baselines ---------------- */

/* Write a long float array initialiser, DEVICE_FLOATS_PER_LINE per line. */
static void emit_floats_lines(FILE *f, const float *x, uint32_t n, const char *indent)
{
    fputc('{', f);
    for (uint32_t k = 0u; k < n; k++) {
        if (k % DEVICE_FLOATS_PER_LINE == 0u) {
            fprintf(f, "\n%s    ", indent);
        } else {
            fputc(' ', f);
        }
        emit_float(f, x[k]);
        fputc(',', f);
    }
    fprintf(f, "\n%s}", indent);
}

/* Write the first rows of a float matrix, one per line (the rest stays zero). */
static void emit_float_rows(FILE *f, const float *x, uint32_t rows, uint32_t cols, const char *indent)
{
    fputc('{', f);
    for (uint32_t r = 0u; r < rows; r++) {
        fprintf(f, "\n%s    ", indent);
        emit_floats(f, &x[r * cols], cols);
        fputc(',', f);
    }
    fprintf(f, "\n%s}", indent);
}

/* Write nn_data.c: the MLP weights. */
static bool export_nn(const baseline_nn_t *nn)
{
    FILE *f = device_open(DEVICE_NN_FILE, "nn_data.c - weights of the MLP baseline");
    if (f == NULL) {
        return false;
    }
    fputs("#include \"nn_data.h\"\n\n", f);
    emit_size_check(f, "NN_INPUTS", NN_INPUTS, "==", "config_shared.h");
    emit_size_check(f, "NN_OUTPUTS", NN_OUTPUTS, "==", "config_shared.h");
    fprintf(f, "\nstatic const float nn_weights[%uu] = ", NN_WEIGHTS(nn->hidden));
    emit_floats_lines(f, nn->w, NN_WEIGHTS(nn->hidden), "");
    fprintf(f, ";\n\nconst baseline_nn_t nn_data = {\n    .hidden = %uu,\n    .block_samples = %uu,\n", nn->hidden, nn->block_samples);
    emit_field(f, "    ", "p_min", nn->p_min);
    emit_field(f, "    ", "p_range", nn->p_range);
    emit_field(f, "    ", "h_max", nn->h_max);
    fputs("    .w = nn_weights,\n};\n", f);
    return fclose(f) == 0;
}

/* Write baselines_data.c (unused horizons left zero). */
static bool export_baselines(const baselines_t *b)
{
    FILE *f = device_open(DEVICE_BASELINES_FILE, "baselines_data.c - fitted baselines");
    if (f == NULL) {
        return false;
    }
    fputs("#include <math.h>\n\n#include \"baselines_data.h\"\n#include \"nn_data.h\"\n\n", f);
    emit_size_check(f, "EVAL_LEVELS", EVAL_LEVELS, "==", "config_shared.h");

    const uint32_t nh = b->n_horizons;
    fputs("\nconst baselines_t baselines_data = {\n", f);
    emit_field(f, "    ", "period", b->period);
    fprintf(f, "    .n_horizons = %uu,\n", nh);

    /* --- AR(p), EWMA, MLP --- */
    fprintf(f, "    .ar_order = %uu,\n", b->ar_order);
    emit_field(f, "    ", "ar_mean", b->ar_mean);
    fputs("    .ar_value = ", f);
    emit_float_rows(f, &b->ar_value[0][0], nh, AR_MAX_ORDER, "    ");
    fputs(",\n    .ar_acc = ", f);
    emit_float_rows(f, &b->ar_acc[0][0], nh, AR_MAX_ORDER, "    ");
    fputs(",\n", f);
    emit_field(f, "    ", "ewma_tau", b->ewma_tau);
    emit_field(f, "    ", "ewma_alpha", b->ewma_alpha);
    fputs("    .nn = &nn_data,\n", f);      /* nn_data.c */

    /* --- Error quantiles --- */
    fputs("    .spread = {\n", f);
    for (uint32_t id = 0u; id < N_SPREAD_BASELINES; id++) {
        fprintf(f, "        [%u] = {  /* %s */\n            .q_value = ", id, baseline_name((baseline_id_t)id));
        emit_float_rows(f, &b->spread[id].q_value[0][0], nh, EVAL_LEVELS, "            ");
        fputs(",\n            .q_acc = ", f);
        emit_float_rows(f, &b->spread[id].q_acc[0][0], nh, EVAL_LEVELS, "            ");
        fputs(",\n        },\n", f);
    }
    fputs("    },\n};\n", f);
    return fclose(f) == 0;
}

/* ---------------- Task decisions ---------------- */

/* Write <name>_decisions, indices relative to the replay start n_train; nothing if empty. */
static void emit_task(FILE *f, const char *name, const pretask_t *task, uint32_t n_train)
{
    if (task->n == 0u) {
        return;
    }
    fprintf(f, "\n/* i (replayed sample), e, progress, choice */\n"
               "static const task_decision_t %s_decisions[%uu] = {\n", name, task->n);
    for (uint32_t k = 0u; k < task->n; k++) {
        const task_decision_t *d = &task->dec[k];
        fprintf(f, "    {%uu, ", d->i - n_train);
        emit_float(f, d->e);
        fputs(", ", f);
        emit_float(f, d->progress);
        fprintf(f, ", %uu},\n", d->choice);
    }
    fputs("};\n", f);
}

/* Write tasks_data.c: the model decisions of both tasks. */
static bool export_tasks(uint32_t n_train, const pretasks_t *pretasks)
{
    FILE *f = device_open(DEVICE_TASKS_FILE, "tasks_data.c - model task decisions replayed by the device");
    if (f == NULL) {
        return false;
    }
    fputs("#include <stddef.h>\n\n#include \"tasks_data.h\"\n", f);
    emit_task(f, "ckpt", &pretasks->ckpt, n_train);
    emit_task(f, "tx", &pretasks->tx, n_train);
    const pretask_t *ckpt = &pretasks->ckpt, *tx = &pretasks->tx;
    fprintf(f, "\nconst tasks_data_t tasks_data = {\n"
               "    .ckpt = { .n_decisions = %uu, .decisions = %s },\n"
               "    .tx = { .n_decisions = %uu, .decisions = %s },\n};\n",
            ckpt->n, (ckpt->n > 0u) ? "ckpt_decisions" : "NULL", tx->n, (tx->n > 0u) ? "tx_decisions" : "NULL");
    return fclose(f) == 0;
}

/* ---------------- Export ---------------- */

bool export_device(const trace_t *tr, uint32_t n_train, const viscum_model_t *model, const baselines_t *replay_base, const pretasks_t *pretasks)
{
    /* --- Write every source, then remove stale files from DEVICE_DIR --- */
    static const char *const WRITTEN[] = {
        DEVICE_MODEL_FILE, DEVICE_FLAGS_FILE, DEVICE_REPLAY_FILE, DEVICE_NN_FILE, DEVICE_BASELINES_FILE, DEVICE_TASKS_FILE
    };
    uint32_t n = pretasks_replay_samples(tr, n_train);
    if (n == 0u || !export_model(model) || !export_replay(tr, n_train, n) || !export_nn(replay_base->nn) || !export_baselines(replay_base) || !export_tasks(n_train, pretasks) ||
        !report_clean(DEVICE_DIR, WRITTEN, ARRAY_LEN(WRITTEN))) {
        fprintf(stderr, "device export failed\n");
        return false;
    }
    return true;
}
