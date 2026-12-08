/* ============================================================
 * config_host.h - Host-only settings (prepare, downstream, common); device-shared ones are in eval/shared/config_shared.h.
 *  1. Settings: free choices.
 *  2. Fixed constants: texts, output paths (also used by scripts).
 * ============================================================ */

#ifndef CONFIG_HOST_H
#define CONFIG_HOST_H

#include "config_shared.h"          /* eval/shared/ */

/* ============================================================
 * 1. SETTINGS
 * ============================================================ */

/* ---------------- Trace input (trace.h) ---------------- */
#define DEFAULT_TRACE_FILE  "eval/data/" ENV_NAME ".csv"
#define DEFAULT_SCALE       1e6          /* trace scale (positional arg): W -> uW */
#define DEFAULT_RESAMPLE    0.0          /* --resample period (s); 0: as recorded */
#define WARMUP_TIME         0.5          /* filter transient skipped (s)  */
#define TRACE_LINE_MAX      256u         /* longest line of a trace file  */
#define TRACE_INIT_CAPACITY 4096u        /* initial samples, doubled when full */

/* ---------------- Split into blocks (trace.h) ----------------
 * Blocks drawn into the training, validation and test parts. */
#define SPLIT_BLOCK         60.0         /* block duration (s); remainder joins the last block */
#define SPLIT_GROUP         10u          /* blocks per draw group: each part takes its share */
#define SPLIT_TEST          2u           /* test blocks per group         */
#define SPLIT_VALID         1u           /* validation blocks per group (--valid: used as test part) */
#define SPLIT_WARMUP        5.0          /* history fed before scoring in a block (s) */

/* ---------------- Sensor outages of the test blocks (trace.h) ----------------
 * Robustness sweeps only (--outage-share, --outage-duration). */
#define OUTAGE_SHARE_MAX    0.9          /* highest --outage-share        */
#define OUTAGE_DURATION_MIN 0.001        /* shortest --outage-duration (s) */

/* ---------------- Sampling of the test part (trace.h) ----------------
 * Robustness sweeps (training part always as recorded): --sample-rate F keeps one test sample in 1 / F; --jitter resamples on an irregular clock. */
#define SAMPLING_RATE_MIN   0.02         /* lowest --sample-rate */
#define SAMPLING_RATE_TOL   1e-6         /* tolerance on 1 / F being an integer */
#define SAMPLING_JITTER_MAX 0.5          /* highest --jitter (intervals stay > 13 % of mean) */

/* ---------------- Random streams ----------------
 * Fixed xorshift seeds (runs vary RNG_SEED only), kept apart by distinct odd constants.
 * tune.py results depend on SPLIT_SEED:
 * retune after changing it. */
#define STREAM_SEED         27u          /* base of the fixed streams     */
#define OUTAGE_SEED         (STREAM_SEED ^ 0xC2B2AE35u)                /* sensor outages */
#define PRETASK_SEED        (STREAM_SEED ^ 0x85EBCA6Bu)                /* task decision states (prepare) */
#define NN_SEED             (STREAM_SEED ^ 0x85EBCA6Bu ^ 0xC2B2AE35u)  /* MLP baseline (prepare) */
#define SPLIT_SEED          (18u ^ 0x9E3779B9u)                        /* draw of the parts */
#define JITTER_SEED         (STREAM_SEED ^ 0x27D4EB2Fu)                /* jittered sampling intervals */

/* ---------------- Model runtime (model_runtime.h) ---------------- */
#define RUNTIME_MAX_HORIZONS 64u        /* horizons per prediction */
#define RUNTIME_MAX_LEVELS  256u         /* quantile levels per prediction */

/* ---------------- Report tables (report.h) ---------------- */
#define REPORT_NAME_WIDTH   12           /* name column width */
#define REPORT_CELL_MAX     64           /* max cell chars (wider than any column) */

/* ============================================================
 * 2. FIXED CONSTANTS
 * ============================================================ */

/* ---------------- Texts ---------------- */
#define TASK_GRIDS_ERROR    "tasks: invalid grids (at most TASK_MAX_HORIZONS horizons, durations multiples of the steps, slots within an announcement)\n"  /* task_grids_init failure (prepare, downstream) */
#define TASK_START_ERROR    "tasks: too short test part or failed initialisation\n"  /* task runs that cannot start (prepare, downstream) */

/* ---------------- Paths (from the project root) ---------------- */
#define OUT_DIR             "eval/out/"
#define ENV_OUT_DIR         OUT_DIR ENV_NAME "/"     /* one folder per energy environment */
#define DEVICE_DIR          "eval/target/data/"      /* device sources, written by prepare */
#define DEVICE_REPLAY_FILE  DEVICE_DIR "replay_data.c"     /* trace replayed by the device */

#endif /* CONFIG_HOST_H */
