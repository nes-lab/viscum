/* ============================================================
 * config_prepare.h - Settings of prepare (host-wide: config_host.h, shared with the device: config_shared.h, environment: shared/env/)
 *  1. Settings: free choices.
 *  2. Fixed constants: derived sizes, output paths (read by Gnuplot).
 * ============================================================ */

#ifndef CONFIG_PREPARE_H
#define CONFIG_PREPARE_H

#include "config_host.h"            /* trace, split, paths, shared settings */

/* ============================================================
 * 1. SETTINGS
 * ============================================================ */

/* ---------------- Training (offline) ---------------- */
#define TRAIN_MOTIF_CAPACITY 16384u      /* training motifs (host only), must not saturate */
#define TRAIN_BUF_CAPACITY  4096u        /* samples of a training motif in progress */
#define PEAK_REFRACTORY     0.3f         /* min time between two peaks (s) */
#define DURATION_WEIGHT     1.0f         /* duration vs shape in the clustering */
#define EXEMPLAR_MEDOIDS    true         /* exemplars refined by weighted k-medoids */
#define NGRAM_CAPACITY      2048u        /* on-device table, filled up to VISCUM_NGRAM_MAX_LOAD */
#define NGRAM_WORK_CAPACITY 8192u        /* counting of every training n-gram */
#define NGRAM_COMPACT       true         /* compact n-gram table (sorted 16-bit keys, 8-bit counts) */

/* ---------------- Baseline fits (baselines_fit.h) ---------------- */
#define BASE_FIT_STRIDE     5u           /* training samples between fitted errors, at least */
#define BASE_MAX_FIT        10000u       /* fitted samples, at most (the stride grows) */
#define BASE_MIN_FIT        2u           /* fitted samples, at least      */
#define BASE_CALIB_FRAC     0.2f         /* last training blocks, unseen by the fit: error quantiles */
#define AR_MIN_TRAIN_PER_ORDER 4u        /* training samples per AR order, at least (AR_MAX_ORDER) */
#define EWMA_TAU_VALUES     {0.02f, 0.05f, 0.1f, 0.2f, 0.5f, 1.0f, 2.0f, 5.0f}  /* EWMA: fitted time constant grid (s) */

/* ---------------- MLP baseline training (nn_fit.h) ---------------- */
#define NN_WINDOW           2.0f         /* input window of the NN_BLOCKS block means (s) */
#define NN_H_MAX            5.0f         /* longest horizon (s), covers every fitted grid */
#define NN_HIDDEN_VALUES    {32u}        /* hidden widths tried, in [1, NN_MAX_HIDDEN]: best validation kept */
#define NN_FIT_HORIZONS     64u          /* training horizons: NN_H_MAX * k / NN_FIT_HORIZONS, k = 1..NN_FIT_HORIZONS */
#define NN_VALID_FRAC       0.2f         /* last fraction of the fitted samples: validation */
#define NN_LR               1e-3         /* Adam learning rate */
#define NN_BETA1            0.9          /* Adam decay of the mean gradient */
#define NN_BETA2            0.999        /* Adam decay of the squared gradient */
#define NN_ADAM_EPS         1e-8         /* Adam denominator floor */
#define NN_BATCH            64u          /* samples per update */
#define NN_EPOCHS           100u         /* epochs, at most */
#define NN_PATIENCE         10u          /* epochs without validation gain before the stop */
#define NN_MIN_STEP         1e-3f        /* initial gap between output-bias quantiles (normalised) */
#define NN_FIT_SOFTPLUS_LINEAR 30.0      /* training softplus: linear above this input */

/* ---------------- Evaluation ---------------- */
#define EVAL_HORIZON_STEP   0.1f         /* evaluation grid: horizons h * EVAL_HORIZON_STEP, h = 1..N_HORIZONS (s) */
#define N_HORIZONS          50u          /* grid size (5 s), <= BASE_MAX_HORIZONS, RUNTIME_MAX_HORIZONS */
#define EVAL_PERIOD         0.5          /* one evaluation every n seconds */
#define VS_POWER            0.5f         /* variogram score: power of the gaps between two horizons, in (0, 2] */
#define VS_INVERSE_LAG      true         /* variogram score: pair weight 1 / lag, else uniform */
#define VS_LEVELS           64u          /* variogram score: comonotone draws at levels (m + 0.5) / VS_LEVELS */
#define EVAL_PARAMS_LEN     96u          /* description of the fitted parameters of a method */
#define OPTION_TEXT_LEN     32u          /* option text (usage) */

/* ---------------- Snapshots (debug) ---------------- */
#define SNAP_PERIOD         10.0         /* regular snapshots period (s)  */
#define SNAP_MAX_REGULAR    32u          /* max regular snapshots         */
#define SNAP_WORST          8u           /* worst snapshots kept          */
#define SNAP_PAST           5.0f         /* trace shown before (s)        */
#define SNAP_HORIZON_MAX    5.0f         /* fan length (s)                */
#define SNAP_HORIZON_STEP   0.1f         /* fan resolution (s)            */
#define SNAP_PATH_LEN       128u         /* path of a fan file in the folder of the exports */

/* ---------------- Task decisions replayed by the device (pretasks.h) ---------------- */
#define PRETASK_PERIOD      0.5f         /* synthetic state period within the replay (s) */
#define PRETASK_MAX_DECISIONS 1024u      /* decisions per task, at most */

/* ---------------- Device export (export.h) ---------------- */
#define REPLAY_DURATION     30.0f        /* replayed trace from the test start, within its first block (s) */
#define DEVICE_FLOATS_PER_LINE 8u        /* floats per line of a long array */

/* ---------------- Regime figures (export.h) ---------------- */
#define ENVELOPE_STEPS      200u         /* resolution of the regime envelopes */

/* ============================================================
 * 2. FIXED CONSTANTS
 * ============================================================ */

/* ---------------- Sizes ---------------- */
#define N_EWMA_TAU          COUNT_OF(EWMA_TAU_VALUES)
#define N_NN_HIDDEN         COUNT_OF(NN_HIDDEN_VALUES)

/* ---------------- Device sources (DEVICE_DIR) ---------------- */
#define DEVICE_MODEL_FILE   DEVICE_DIR "viscum_data.c"     /* model as const initialisers (flash) */
#define DEVICE_FLAGS_FILE   DEVICE_DIR "viscum_model_flags.cmake"  /* library sizes the model needs */
#define DEVICE_BASELINES_FILE DEVICE_DIR "baselines_data.c"  /* fitted baselines (flash) */
#define DEVICE_TASKS_FILE   DEVICE_DIR "tasks_data.c"      /* model task decisions (pretasks.h) */
#define DEVICE_NN_FILE      DEVICE_DIR "nn_data.c"         /* weights of the MLP baseline (flash), shared by the baselines */

/* ---------------- Exports (Gnuplot), one folder per process ---------------- */
/* Exports go to PREPARE_DIR "/" or PREPARE_DIR "-<ablation>/" (export_path). */
#define PREPARE_DIR         ENV_OUT_DIR "prepare"
#define EXPORT_PATH_LEN     256u         /* path of an export file, folder included */
#define TRAINING_DIR        "training/"
#define EVAL_DIR            "eval/"
#define SNAP_DIR            "snapshots/"
#define TRACE_FILE          TRAINING_DIR "trace.csv"
#define RECONSTRUCTION_FILE TRAINING_DIR "reconstruction.csv"
#define REGIMES_FILE        TRAINING_DIR "regimes.csv"
#define REGIME_ENVELOPES_FILE TRAINING_DIR "regime_envelopes.csv"
#define REGIME_STATS_FILE   TRAINING_DIR "regime_stats.csv"
#define METRICS_FILE        EVAL_DIR "metrics.csv"
#define VS_FILE             EVAL_DIR "vs.csv"
#define SNAP_INDEX_FILE     SNAP_DIR "index.csv"
#define SNAP_TRACE_FILE     SNAP_DIR "trace.csv"
#define SNAP_MOTIFS_FILE    SNAP_DIR "motifs.csv"
#define SNAP_FAN_FORMAT     SNAP_DIR "fan_%s.csv"    /* one per method */
#define REPORT_FILE         "report.txt"

#endif /* CONFIG_PREPARE_H */
