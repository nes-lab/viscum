/* ============================================================
 * main.c - prepare
 *
 *  1. Train the model on the training part of a trace.
 *  2. Export it to eval/target/data/ with the replayed test start and the model's task decisions (skipped with --ablation).
 *  3. Evaluate every method on the test part.
 * Outputs in eval/out/<env>/prepare[-<ablation>]/.
 * --valid and --tune never see the test blocks; --robust evaluates on a perturbed test part and writes no file.
 * Usage: --help.
 * ============================================================ */

#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "config_prepare.h"
#include "trace.h"
#include "report.h"
#include "train.h"
#include "baselines_fit.h"
#include "nn_fit.h"
#include "pretasks.h"
#include "export.h"
#include "eval.h"

/* Training option --name=value, mapped to a train_params_t field. */
typedef enum { OPT_U32, OPT_BOOL, OPT_FLOAT } opt_kind_t;

typedef struct {
    const char *name;
    const char *arg;                        /* value placeholder of the usage */
    opt_kind_t  kind;
    size_t      offset;
    const char *help;
} option_t;

static const option_t OPTIONS[] = {
    { "regimes",    "N",   OPT_U32,   offsetof(train_params_t, n_regimes),     "regimes" },
    { "exemplars",  "N",   OPT_U32,   offsetof(train_params_t, n_exemplars),   "exemplars per regime" },
    { "medoids",    "0|1", OPT_BOOL,  offsetof(train_params_t, medoids),       "exemplars refined by k-medoids, weighted" },
    { "order",      "N",   OPT_U32,   offsetof(train_params_t, hist_order),    "n-gram history order" },
    { "samples",    "N",   OPT_U32,   offsetof(train_params_t, n_samples),     "sampled paths per prediction, best a power of 2" },
    { "min-obs",    "N",   OPT_U32,   offsetof(train_params_t, ngram_min_obs), "rarer n-gram contexts are skipped" },
    { "peak-q",     "Q",   OPT_FLOAT, offsetof(train_params_t, peak_quantile), "peak threshold quantile" },
    { "max-dur",    "S",   OPT_FLOAT, offsetof(train_params_t, max_dur),       "motifs without peak cut after S s" },
    { "sigma",      "X",   OPT_FLOAT, offsetof(train_params_t, sigma),         "prefix likelihood scale, scaled units" },
    { "offset-tau", "S",   OPT_FLOAT, offsetof(train_params_t, offset_tau),    "convergence to the mean value, 0: none" },
    { "compact",    "0|1", OPT_BOOL,  offsetof(train_params_t, ngram_compact), "compact n-gram table" },
};
static const uint32_t N_OPTIONS = ARRAY_LEN(OPTIONS);

/* Horizons predicted by the device: the exported baselines are fitted at them. */
static const float REPLAY_HORIZONS[N_REPLAY_HORIZONS] = REPLAY_HORIZON_VALUES;

/* Write the value of option o in prm as text (bool: 0|1). */
static void option_value(const option_t *o, const train_params_t *prm, char *buf, size_t size)
{
    const char *field = (const char *)prm + o->offset;
    switch (o->kind) {
    case OPT_U32:   (void)snprintf(buf, size, "%u", *(const uint32_t *)field); break;
    case OPT_BOOL:  (void)snprintf(buf, size, "%s", *(const bool *)field ? "1" : "0"); break;
    case OPT_FLOAT: (void)snprintf(buf, size, "%.3g", (double)*(const float *)field); break;
    }
}

/* Print the usage, with the defaults of prm. */
static void print_usage(const char *prog, const train_params_t *prm)
{
    printf("Usage: %s [trace.csv] [scale] [--option=value ...]\n"
           "Train the model on a trace and export it to the device (eval/target/).\n"
           "An argument may hold several space-separated ones (debugger inputs).\n\n"
           "Trace:\n", prog);
    trace_input_usage();
    printf("\nOptions:\n");
    for (uint32_t k = 0u; k < N_OPTIONS; k++) {
        char opt[OPTION_TEXT_LEN], value[OPTION_TEXT_LEN];
        (void)snprintf(opt, sizeof(opt), "--%s=%s", OPTIONS[k].name, OPTIONS[k].arg);
        option_value(&OPTIONS[k], prm, value, sizeof(value));
        printf("  %-19s%s (default: %s)\n", opt, OPTIONS[k].help, value);
    }
    printf("  --ablation=NAME    none, fixed-windows, no-ngram, no-prefix, no-reversion (train.h);\n"
           "                     overrides the other settings; exports in prepare-NAME/,\n"
           "                     no device export (default: %s)\n"
           "  --valid            validation run: test blocks dropped, validation blocks as test part\n"
           "  --tune             validation run of the model alone, no export: prints\n"
           "                     \"tune: pl=X cost=us\" (eval/host/tune/tune.py)\n"
           "  --robust           evaluation of every method, no file written: prints the\n"
           "                     \"robust:\" lines (eval/host/robust/robust.py); needed by\n"
           "                     --sample-rate, --jitter and --outage-*\n"
           "  -h, --help         print this help and exit\n",
           train_ablation_name(prm->ablation));
}

/* Parse one option into prm or the flags.
 * False if unknown. */
static bool parse_option(const char *arg, train_params_t *prm, bool *valid, bool *tune, bool *robust)
{
    if (strcmp(arg, "--robust") == 0) {
        *robust = true;
        return true;
    }
    if (strcmp(arg, "--valid") == 0) {
        *valid = true;
        return true;
    }
    if (strcmp(arg, "--tune") == 0) {
        *valid = true;
        *tune = true;
        return true;
    }
    const char *eq = strchr(arg, '=');
    if (eq == NULL) {
        return false;
    }
    const char *name = arg + 2;
    size_t len = (size_t)(eq - name);
    const char *v = eq + 1;
    if (len == strlen("ablation") && strncmp(name, "ablation", len) == 0) {
        return train_ablation_parse(v, &prm->ablation);
    }
    for (uint32_t k = 0u; k < N_OPTIONS; k++) {
        const option_t *o = &OPTIONS[k];
        if (len != strlen(o->name) || strncmp(name, o->name, len) != 0) {
            continue;
        }
        char *field = (char *)prm + o->offset;
        switch (o->kind) {
        case OPT_U32:   *(uint32_t *)field = (uint32_t)atoi(v); break;
        case OPT_BOOL:  *(bool *)field     = (atoi(v) != 0);    break;
        case OPT_FLOAT: *(float *)field    = (float)atof(v);    break;
        }
        return true;
    }
    return false;
}

int main(int argc, char **argv)
{
    trace_input_t input;
    trace_input_default(&input);
    bool valid = false;
    bool tune = false;
    bool robust = false;
    train_params_t prm;
    train_params_default(&prm);

    /* ======== Parse the arguments ======== */
    /* An argument may hold several space-separated ones (debugger inputs). */
    for (int a = 1; a < argc; a++) {
        for (char *arg = strtok(argv[a], " \t"); arg != NULL; arg = strtok(NULL, " \t")) {
            if (strcmp(arg, "--help") == 0 || strcmp(arg, "-h") == 0) {
                print_usage(argv[0], &prm);
                return 0;
            }
            trace_arg_t r = trace_input_parse(&input, arg);
            if (r == TRACE_ARG_OTHER && parse_option(arg, &prm, &valid, &tune, &robust)) {
                continue;
            }
            if (r != TRACE_ARG_TAKEN) {
                fprintf(stderr, "unknown or invalid argument: %s\n", arg);
                return 1;
            }
        }
    }

    if (robust && tune) {
        fprintf(stderr, "--robust and --tune exclude each other\n");
        return 1;
    }
    if (!robust && trace_input_perturbed(&input)) {
        fprintf(stderr, "--sample-rate, --jitter and --outage-* need --robust: the export and the report keep the recorded trace\n");
        return 1;
    }
    const bool quiet = tune || robust;      /* no file written */

    static trace_t trace;
    static viscum_model_t model;
    static train_result_t train;
    static baseline_nn_t nn;                /* MLP baseline, shared by every fitted grid */
    static float nn_weights[NN_MAX_WEIGHTS];
    static baselines_t replay_baselines;    /* fitted at the replay horizons (device) */
    static pretasks_t pretasks;
    static eval_result_t results;

    /* ======== Load the trace ======== */
    if (!quiet) {
        if (!export_open_dir(prm.ablation)) {
            return 1;
        }
        (void)report_open(export_path(REPORT_FILE));  /* console only on failure */
    }

    /* Split into training/test parts; perturb the test part (--robust) */
    uint32_t n_train, n_off;
    if (!trace_input_load(&input, valid, &trace, &n_train, &n_off)) {
        report_close();
        return 1;
    }

    if (robust) {
        const uint32_t reads = trace_reads(&trace, n_train);
        printf("robust: env=%s samples=%u lost=%.6g\n", ENV_NAME, reads, (reads > 0u) ? (double)n_off / (double)reads : 0.0);
    } else if (!tune) {
        report_printf("environment %s%s, %u run%s\n", ENV_NAME, valid ? " [valid]" : "", DEFAULT_RUNS, (DEFAULT_RUNS > 1u) ? "s" : "");
    }

    /* ======== Train the model ======== */
    bool ok = train_model(&trace, n_train, &prm, &model, &train) && (quiet || export_training(&trace, n_train, &model, &train));

    /* ======== Tune the parameters: model alone, no export ======== */
    if (tune) {
        float pl;
        double cost;
        ok = ok && eval_tune(&trace, n_train, &model, &pl, &cost);
        if (ok) {
            report_printf("tune: pl=%.6g cost=%.4g\n", pl, cost);
        }
        trace_free(&trace);
        return ok ? 0 : 1;
    }

    /* ======== Sweep: evaluate every method on the perturbed test part, no file written ======== */
    if (robust) {
        ok = ok && nn_fit(&nn, nn_weights, &trace, n_train) && baselines_fit(&replay_baselines, &trace, n_train, REPLAY_HORIZONS, N_REPLAY_HORIZONS, &nn);
        ok = ok && eval_run(&trace, n_train, &model, &nn, &replay_baselines, DEFAULT_RUNS, false, &results);
        if (ok) {
            eval_robust_report(&results);
        }
        trace_free(&trace);
        return ok ? 0 : 1;
    }

    /* ======== Prepare the replay of the device and export it ======== */
    ok = ok && nn_fit(&nn, nn_weights, &trace, n_train) && baselines_fit(&replay_baselines, &trace, n_train, REPLAY_HORIZONS, N_REPLAY_HORIZONS, &nn);
    if (prm.ablation == ABLATION_NONE) {
        ok = ok && pretasks_run(&trace, n_train, &model, &pretasks) && export_device(&trace, n_train, &model, &replay_baselines, &pretasks);
    }

    /* ======== Evaluate every method: baselines fitted at the evaluation grid ======== */
    ok = ok && eval_run(&trace, n_train, &model, &nn, &replay_baselines, DEFAULT_RUNS, true, &results) && eval_report(&results);

    report_close();
    trace_free(&trace);
    return ok ? 0 : 1;
}
