/* ============================================================
 * viscum_export.c - Model export as C source (offline only)
 * ============================================================ */

#include <math.h>

#include "viscum_export.h"

#define KEYS_PER_LINE 12u                   /* compact n-gram keys per line */

/* ---------------- C literals ---------------- */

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

static void emit_floats(FILE *f, const float *x, uint32_t n)
{
    fputc('{', f);
    for (uint32_t k = 0u; k < n; k++) {
        fputs((k > 0u) ? ", " : "", f);
        emit_float(f, x[k]);
    }
    fputc('}', f);
}

static void emit_u8s(FILE *f, const uint8_t *x, uint32_t n)
{
    fputc('{', f);
    for (uint32_t k = 0u; k < n; k++) {
        fprintf(f, (k > 0u) ? ", %u" : "%u", x[k]);
    }
    fputc('}', f);
}

static void emit_field(FILE *f, const char *indent, const char *field, float x)
{
    fprintf(f, "%s.%s = ", indent, field);
    emit_float(f, x);
    fputs(",\n", f);
}

/* Compile-time check of a library size the model depends on. */
static void emit_size_check(FILE *f, const char *macro, uint32_t value, const char *op, const char *source)
{
    fprintf(f, "#if !(%s %s %uu)\n#error \"%s must be %s %u (%s)\"\n#endif\n", macro, op, value, macro, op, value, source);
}

/* ---------------- Model parts ---------------- */

/* Regime set initialiser (.regimes). */
static void emit_regimes(FILE *f, const viscum_regime_set_t *rs)
{
    fprintf(f, "    .regimes = {\n        .n_regimes = %uu,\n        .regimes = {\n", rs->n_regimes);
    for (uint32_t c = 0u; c < rs->n_regimes; c++) {
        const viscum_regime_t *r = &rs->regimes[c];
        fprintf(f, "            { .ex_first = %uu, .ex_count = %uu, .ex_weight = %uu,\n"
                   "              .centroid = ",
                r->ex_first, r->ex_count, r->ex_weight);
        emit_floats(f, r->centroid, VISCUM_FEAT_DIM);
        fputs(",\n              .mean = ", f);
        emit_float(f, r->mean);
        fputs(" },\n", f);
    }
    fputs("        },\n", f);

    /* Feature scales and quantisation steps */
    const char *in = "        ";
    emit_field(f, in, "mean_dur", rs->mean_dur);
    emit_field(f, in, "inv_std_dur", rs->inv_std_dur);
    emit_field(f, in, "w_dur", rs->w_dur);
    emit_field(f, in, "mean_shape", rs->mean_shape);
    emit_field(f, in, "inv_std_shape", rs->inv_std_shape);
    emit_field(f, in, "dur_step", rs->dur_step);
    emit_field(f, in, "shape_lo", rs->shape_lo);
    emit_field(f, in, "shape_step", rs->shape_step);

    /* Exemplars and their areas */
    fprintf(f, "        .n_exemplars = %uu,\n        .exemplars = {\n", rs->n_exemplars);
    for (uint32_t j = 0u; j < rs->n_exemplars; j++) {
        const viscum_exemplar_t *ex = &rs->exemplars[j];
        fprintf(f, "            {%u, %u, ", ex->duration, ex->weight);
        emit_u8s(f, ex->shape, VISCUM_MOTIF_POINTS);
        fputs("},\n", f);
    }
    fputs("        },\n        .areas = ", f);
    emit_floats(f, rs->areas, rs->n_exemplars);
    fputs(",\n    },\n", f);
}

/* N-gram storage: the compact table if any, else the hash table (used slots at their positions: probing depends on them). */
static void emit_ngram_storage(FILE *f, const viscum_predictor_t *pred, const char *name)
{
    /* --- Compact table: keys, then counts --- */
    const viscum_ngram_compact_t *ct = &pred->compact;
    if (ct->keys != NULL) {
        uint32_t n = (ct->n > 0u) ? ct->n : 1u;     /* no empty array: keys != NULL selects it */
        fprintf(f, "static const uint16_t %s_ngram_keys[%u] = {", name, n);
        for (uint32_t k = 0u; k < n; k++) {
            fprintf(f, "%s0x%04Xu", (k % KEYS_PER_LINE == 0u) ? "\n    " : " ", (k < ct->n) ? ct->keys[k] : 0u);
            fputs((k + 1u < n) ? "," : "\n", f);
        }
        fprintf(f, "};\n\nstatic const uint8_t %s_ngram_cnts[%u] = {\n", name, n * ct->n_regimes);
        for (uint32_t k = 0u; k < n; k++) {
            fputs("    ", f);
            for (uint32_t c = 0u; c < ct->n_regimes; c++) {
                fprintf(f, "%u,%s", (k < ct->n) ? ct->cnts[k * ct->n_regimes + c] : 0u, (c + 1u < ct->n_regimes) ? " " : "\n");
            }
        }
        fputs("};\n\n", f);
        return;
    }

    /* --- Hash table --- */
    const viscum_ngram_table_t *t = &pred->ngrams;
    fprintf(f, "/* Hash table (not compact): read only, the library takes it non-const. */\n"
               "static const viscum_ngram_t %s_ngram_entries[%uu] = {\n", name, t->cap);
    for (uint32_t i = 0u; i < t->cap; i++) {
        const viscum_ngram_t *e = &t->entries[i];
        if (e->hist_len == 0u) {
            continue;
        }
        fprintf(f, "    [%u] = { .hist = ", i);
        emit_u8s(f, e->hist, VISCUM_NGRAM_MAX_ORDER);
        fprintf(f, ", .hist_len = %u, .obs_cnts = {", e->hist_len);
        for (uint32_t c = 0u; c < VISCUM_MAX_REGIMES; c++) {
            fprintf(f, (c > 0u) ? ", %u" : "%u", e->obs_cnts[c]);
        }
        fputs("} },\n", f);
    }
    fputs("};\n\n", f);
}

/* Predictor initialiser (.pred), on emit_ngram_storage's arrays. */
static void emit_predictor(FILE *f, const viscum_predictor_t *pred, const char *name)
{
    const viscum_pred_cfg_t *cfg = &pred->cfg;
    fprintf(f, "    .pred = {\n        .cfg = { .hist_order = %uu, .n_samples = %uu, .ngram_min_obs = %uu,\n"
               "                 .sigma = ", cfg->hist_order, cfg->n_samples, cfg->ngram_min_obs);
    emit_float(f, cfg->sigma);
    fputs(", .offset_tau = ", f);
    emit_float(f, cfg->offset_tau);
    fputs(" },\n        .p_min = ", f);
    emit_float(f, pred->p_min);
    fputs(",\n        .p_max = ", f);
    emit_float(f, pred->p_max);
    fprintf(f, ",\n        .resid = { .n = %uu, .q = ", pred->resid.n);
    emit_floats(f, pred->resid.q, VISCUM_RESID_POINTS);
    fputs(" },\n        .unigram = {", f);
    for (uint32_t c = 0u; c < VISCUM_MAX_REGIMES; c++) {
        fprintf(f, (c > 0u) ? ", %uu" : "%uu", pred->unigram[c]);
    }
    fputs("},\n", f);
    if (pred->compact.keys != NULL) {
        fprintf(f, "        .ngrams = { .entries = NULL, .cap = 0u, .used = 0u },\n"
                   "        .compact = { .keys = %s_ngram_keys, .cnts = %s_ngram_cnts, .n = %uu, .n_regimes = %uu },\n",
                name, name, pred->compact.n, pred->compact.n_regimes);
    } else {
        fprintf(f, "        .ngrams = { .entries = (viscum_ngram_t *)%s_ngram_entries, .cap = %uu, .used = %uu },\n"
                   "        .compact = { .keys = NULL, .cnts = NULL, .n = 0u, .n_regimes = 0u },\n",
                name, pred->ngrams.cap, pred->ngrams.used);
    }
    fputs("    },\n", f);
}

/* ---------------- Export ---------------- */

bool viscum_export_model_c(FILE *f, const viscum_model_t *model, const char *name, const char *include)
{
    if (f == NULL || model == NULL || name == NULL || name[0] == '\0') {
        return false;
    }

    /* --- Includes and size checks --- */
    const viscum_regime_set_t *rs = &model->regimes;
    fprintf(f, "/* %s - trained Viscum model - generated by viscum_export_model_c, do not edit. */\n\n", name);
    fprintf(f, "#include <stddef.h>\n#include <math.h>\n\n#include \"%s\"\n\n", (include != NULL) ? include : "viscum_runtime.h");
    emit_size_check(f, "VISCUM_MAX_EXEMPLARS", rs->n_exemplars, "==", "model definitions");
    emit_size_check(f, "VISCUM_PRED_MAX_SAMPLES", model->pred.cfg.n_samples, ">=", "model definitions");
    emit_size_check(f, "VISCUM_MAX_REGIMES", VISCUM_MAX_REGIMES, "==", "viscum_config.h");
    emit_size_check(f, "VISCUM_MOTIF_POINTS", VISCUM_MOTIF_POINTS, "==", "viscum_config.h");
    emit_size_check(f, "VISCUM_RESID_POINTS", VISCUM_RESID_POINTS, "==", "viscum_config.h");
    emit_size_check(f, "VISCUM_NGRAM_MAX_ORDER", VISCUM_NGRAM_MAX_ORDER, "==", "viscum_config.h");
    fputc('\n', f);

    /* --- N-gram storage, then the model referencing it --- */
    emit_ngram_storage(f, &model->pred, name);
    const viscum_motif_cfg_t *mc = &model->motif_cfg;
    fprintf(f, "const viscum_model_t %s = {\n    .motif_cfg = { .peak_thr = ", name);
    emit_float(f, mc->peak_thr);
    fputs(", .max_dur = ", f);
    emit_float(f, mc->max_dur);
    fputs(", .refractory = ", f);
    emit_float(f, mc->refractory);
    fputs(" },\n", f);
    emit_regimes(f, rs);
    emit_predictor(f, &model->pred, name);
    fputs("};\n", f);
    return ferror(f) == 0;
}

bool viscum_export_definitions(FILE *f, const viscum_model_t *model, const char *prefix, const char *suffix)
{
    if (f == NULL || model == NULL) {
        return false;
    }
    const char *pre = (prefix != NULL) ? prefix : "";
    const char *suf = (suffix != NULL) ? suffix : "\n";
    fprintf(f, "%sVISCUM_MAX_EXEMPLARS=%uu%s", pre, model->regimes.n_exemplars, suf);
    fprintf(f, "%sVISCUM_PRED_MAX_SAMPLES=%uu%s", pre, model->pred.cfg.n_samples, suf);
    return ferror(f) == 0;
}
