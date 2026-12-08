/* ============================================================
 * main.c - Downstream task simulation (checkpointing, transmission) with the model compiled from the prepare export and its measured decision energy (energy.h).
 *
 * The trace is split as prepare does; its test part must start with the device replay samples (replay_data.h).
 * Report and figures go to DOWNSTREAM_DIR.
 * Usage: --help.
 * ============================================================ */

#include <stdio.h>
#include <string.h>

#include "config_downstream.h"
#include "trace.h"
#include "report.h"
#include "simulation.h"
#include "figures.h"
#include "energy.h"
#include "viscum_data.h"            /* eval/target/ */
#include "replay_data.h"

/* True if the test part starts with the device replay samples (same trace, scale, split). */
static bool trace_matches_export(const trace_t *tr, uint32_t n_train)
{
    const replay_t *rp = &replay_data;
    if (rp->n_samples == 0u || n_train + rp->n_samples > tr->n) {
        return false;
    }
    for (uint32_t k = 0u; k < rp->n_samples; k++) {
        float t, p;
        if (!trace_read(tr, n_train + k, &t, &p) || t != rp->samples[k].t || p != rp->samples[k].p) {
            return false;
        }
    }
    return true;
}

/* Run both tasks n_runs times (run k seeded RUN_SEED(k)), print the tables and write the figures (first run) and utility curves. */
static bool run_tasks(const trace_t *tr, uint32_t n_train, const decide_energy_t *en, uint32_t n_runs)
{
    /* --- State (static: large), task grids --- */
    static model_runtime_t runtime;
    static task_grid_t ckpt_grid;
    static task_grid_t tx_grid;
    static ckpt_result_t ckpt_res;
    static tx_result_t tx_res;
    static ckpt_table_t ckpt_table;
    static tx_table_t tx_table;
    static ckpt_log_t ckpt_log;
    static tx_log_t tx_log;
    if (!task_grids_init(&ckpt_grid, &tx_grid)) {
        fputs(TASK_GRIDS_ERROR, stderr);
        return false;
    }

    /* --- Runs, recording the first --- */
    bool ok = task_logs_alloc(&ckpt_log, &tx_log, tr->n - n_train);
    for (uint32_t k = 0u; ok && k < n_runs; k++) {
        ok = ckpt_run(tr, n_train, &viscum_model, &runtime, RUN_SEED(k), &ckpt_grid, en->ckpt, &ckpt_res, (k == 0u) ? &ckpt_log : NULL) &&
             tx_run(tr, n_train, &viscum_model, &runtime, RUN_SEED(k), &tx_grid, en->tx, &tx_res, (k == 0u) ? &tx_log : NULL);
        if (ok) {
            ckpt_accumulate(&ckpt_res, &ckpt_table);
            tx_accumulate(&tx_res, &tx_table);
        }
    }

    /* --- Tables, figures --- */
    if (ok) {
        ckpt_report(&ckpt_table);
        tx_report(&tx_table);
        ok = task_figures_ckpt(tr, n_train, &ckpt_log) && task_figures_tx(tr, &tx_log) && task_figures_utility(&tx_table);
    } else {
        fputs(TASK_START_ERROR, stderr);
    }
    task_logs_free(&ckpt_log, &tx_log);
    return ok;
}

int main(int argc, char **argv)
{
    /* --- Parse the arguments --- */
    trace_input_t input;
    trace_input_default(&input);
    for (int a = 1; a < argc; a++) {
        const char *arg = argv[a];
        if (strcmp(arg, "--help") == 0 || strcmp(arg, "-h") == 0) {
            printf("Usage: %s [trace.csv] [scale] [--resample=S]\n"
                   "Simulate the downstream tasks with the model exported by prepare (eval/target/data/)\n"
                   "and the decision costs measured on the device (%s).\n"
                   "The trace input must be the one of prepare.\n\n", argv[0], ENERGY_FILE);
            trace_input_usage();
            return 0;
        }
        if (trace_input_parse(&input, arg) != TRACE_ARG_TAKEN) {
            fprintf(stderr, "unknown or invalid argument: %s\n", arg);
            return 1;
        }
    }
    if (trace_input_perturbed(&input)) {
        fprintf(stderr, "--sample-rate, --rate, --jitter and --outage-* are for the robustness sweeps only (prepare --robust)\n");
        return 1;
    }

    /* --- Output folders and report --- */
    static const char *const DIRS[] = { OUT_DIR, ENV_OUT_DIR, DOWNSTREAM_DIR };
    if (!report_mkdirs(DIRS, ARRAY_LEN(DIRS))) {
        return 1;
    }
    (void)report_open(DOWNSTREAM_REPORT_FILE);  /* failure: console only */

    /* --- Load and split the trace, check it against the export --- */
    static trace_t trace;
    uint32_t n_train, n_off;
    if (!trace_input_load(&input, false, &trace, &n_train, &n_off)) {
        report_close();
        return 1;
    }
    bool ok = trace_matches_export(&trace, n_train);
    if (!ok) {
        fprintf(stderr, "%s (scale %.4g) does not match the samples exported by prepare (%s): "
                "run prepare on it, without --valid, with the same --resample\n", input.file, input.scale, DEVICE_REPLAY_FILE);
    }

    /* --- Load decision costs, run the tasks --- */
    decide_energy_t energy;
    if (ok) {
        report_printf("environment %s, %u run%s\n", ENV_NAME, DEFAULT_RUNS, (DEFAULT_RUNS > 1u) ? "s" : "");
        ok = energy_load(&energy) && run_tasks(&trace, n_train, &energy, DEFAULT_RUNS);
    }
    report_close();
    trace_free(&trace);
    return ok ? 0 : 1;
}
