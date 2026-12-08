/* ============================================================
 * config_shared.h - Settings shared by the host applications and the device.
 * Per-environment: env/env_<name>.h (ENV_HEADER); host-only:
 * eval/host/common/config_host.h.
 *  1. Settings: free choices.
 *  2. Fixed constants: table indices, data layouts, derived sizes.
 * ============================================================ */

#ifndef CONFIG_SHARED_H
#define CONFIG_SHARED_H

#include <stdint.h>

/* Energy environment (ENV_NAME, ENV_HEADER set by eval/shared/environment.cmake) */
#if !defined(ENV_NAME) || !defined(ENV_HEADER)
#error "ENV_NAME and ENV_HEADER undefined: build with eval/shared/environment.cmake"
#endif
#include ENV_HEADER

/* ============================================================
 * 1. SETTINGS
 * ============================================================ */

/* ---------------- Tolerances ---------------- */
#define VALUE_EPS           1e-6f        /* smallest meaningful value gap (scaled units) */
#define TIME_EPS            1e-4f        /* float rounding of times and of step counts (s, steps) */

/* ---------------- Runtime ---------------- */
#define RUNTIME_MOTIF_CAPACITY 8u        /* closed motifs: n-gram history (and snapshots) */
#define RNG_SEED            27u          /* model sampling seed (device, run 0 of the host) */
#define DEFAULT_RUNS        10u          /* runs of the model inference (prepare, downstream, device), >= 1: mean and std over them */
#define RUNTIME_BUF_CAPACITY 192u        /* samples of the motif in progress: >= MOTIF_MAX_DUR / period + 3 */

/* ---------------- Evaluation ---------------- */
/* Quantile levels, increasing and symmetric: bounds of the central intervals 95 %, 87.5 %, ..., 12.5 % (16-bin grid) and the median.
 * Interval k: levels k and EVAL_LEVELS - 1 - k. */
#define EVAL_QUANTILES      {0.025f, 0.0625f, 0.125f, 0.1875f, 0.25f, 0.3125f, 0.375f, 0.4375f, 0.5f, \
                             0.5625f, 0.625f, 0.6875f, 0.75f, 0.8125f, 0.875f, 0.9375f, 0.975f}
#define REPLAY_HORIZON_VALUES {0.1f, 0.25f, 0.5f, 1.0f, 2.0f, 5.0f}  /* horizons predicted by the device (s) */

/* ---------------- Baselines ---------------- */
#define BASE_MAX_HORIZONS   64u          /* fitted horizons: evaluation or snapshot fan grid */
#define AR_MAX_ORDER        256u         /* AR(p): order chosen by BIC up to this */

/* ---------------- Baselines: MLP ----------------
 * Inputs: NN_BLOCKS block means over the last NN_WINDOW s (oldest first), the last value, the horizon; two tanh hidden layers; outputs:
 * EVAL_LEVELS quantiles of the value, then of the mean value up to the horizon.
 * Weight layout: baseline_nn_t (baselines.h). */
#define NN_BLOCKS           32u          /* block means of the input window */
#define NN_MAX_HIDDEN       32u          /* max hidden units per layer (NN_HIDDEN_VALUES): sizes the device scratch */

/* ---------------- Downstream tasks ---------------- */
#define TASK_MAX_HORIZONS   64u          /* horizons of a task grid, at most (tasks.h) */

/* ---------------- Downstream tasks: checkpointing (CKPT) ----------------
 * Scaled units (uJ, uW by default). */
#define CKPT_DURATION       3.0f         /* computation time of one task (s) */
#define CKPT_POWER          80.0f        /* consumption while computing   */
#define CKPT_E_MAX          200.0f       /* capacitor capacity            */
#define CKPT_E_INIT         134.0f       /* stored energy at the start    */
#define CKPT_E_OFF          14.0f        /* brown-out: progress since the last checkpoint lost */
#define CKPT_E_ON           134.0f       /* restart after a brown-out     */
#define CKPT_E_CRIT         100.0f       /* critical threshold: one decision per task below it */
#define CKPT_ENERGY         60.0f        /* cost of one checkpoint        */
#define CKPT_RESTORE_ENERGY 6.0f         /* cost of a restart from a checkpoint */
#define CKPT_RISK           0.2f         /* share of sampled paths where the task may fail, when the model goes on */
#define CKPT_HORIZON_STEP   0.25f        /* horizons sampling the remaining computation time (s) */

/* ---------------- Downstream tasks: transmission (TX) ----------------
 * Rendezvous announced in advance.
 * Scaled units (uJ, uW by default). */
#define TX_SLOTS            4u           /* slots of one announcement, in [1, TX_MAX_SLOTS] */
#define TX_PERIOD           5.0f         /* between two announcements (s) */
#define TX_LEAD             0.8f         /* first slot after the announcement (s), > 0, TX_LEAD + TX_DURATION <= TX_PERIOD / TX_SLOTS */
#define TX_DURATION         0.2f         /* reception of one slot (s), > 0: the grid holds the start and the end of every slot */
#define TX_POWER            300.0f       /* consumption while receiving    */
#define TX_E_MAX            100.0f       /* capacitor capacity: holds a decision of the model and a reception */
#define TX_E_INIT           67.0f        /* stored energy at the start    */
#define TX_E_OFF            7.0f         /* brown-out: reception failed, promise broken */
#define TX_E_ON             67.0f        /* restart after a brown-out     */
#define TX_RISK             0.20f        /* share of sampled paths where a committed slot may fail, when the model commits it */
#define TX_PATHS            8u           /* paths per model decision, <= N_SAMPLES (Sobol: power of 2); cost grows with it */

/* ============================================================
 * 2. FIXED CONSTANTS
 * ============================================================ */

/* Number of values of a list initialiser {a, b, ...}, of elements of an array. */
#define COUNT_OF(values)    ((uint32_t)(sizeof((float[])values) / sizeof(float)))
#define ARRAY_LEN(array)    ((uint32_t)(sizeof(array) / sizeof((array)[0])))

/* ---------------- Runtime ---------------- */
#define RUN_SEED(k)         (RNG_SEED + (k))  /* seed of run k: only the model inference varies */

/* ---------------- Methods ---------------- */
/* Scored methods (result table indices): the model, then baseline id at 1 + id (baselines.h, persistence first). */
#define METHOD_MODEL        0u
#define METHOD_PERSIST      1u           /* reference of the pinball loss skill */
#define N_BASELINES         4u
#define N_METHODS           (1u + N_BASELINES)
#define N_SPREAD_BASELINES  (N_BASELINES - 1u)  /* spread by their errors: all but the MLP (last) */

/* ---------------- Evaluation ---------------- */
#define N_INTERVALS         8u           /* central intervals of EVAL_QUANTILES */
#define EVAL_LEVELS         (2u * N_INTERVALS + 1u)  /* quantile levels of EVAL_QUANTILES */
#define N_REPLAY_HORIZONS   COUNT_OF(REPLAY_HORIZON_VALUES)

/* ---------------- Baselines: MLP ---------------- */
#define NN_FEATURES         (NN_BLOCKS + 1u)        /* blocks, last value */
#define NN_INPUTS           (NN_FEATURES + 1u)      /* features, horizon */
#define NN_OUTPUTS          (2u * EVAL_LEVELS)      /* quantiles of the value and of the mean value */
#define NN_WEIGHTS(hidden)  ((hidden) * (NN_INPUTS + 1u) + (hidden) * ((hidden) + 1u) + NN_OUTPUTS * ((hidden) + 1u))  /* 3 dense layers with biases */
#define NN_MAX_WEIGHTS      NN_WEIGHTS(NN_MAX_HIDDEN)
/* Softplus of the MLP quantile gaps: linear above this input (no expf overflow). */
#define NN_SOFTPLUS_LINEAR  20.0f

/* ---------------- Downstream tasks: transmission ---------------- */
/* A plan is packed in a uint32_t (task_decision_t): TX_SLOT_BITS bits per slot. */
#define TX_SLOT_BITS        8u
#define TX_MAX_SLOTS        (32u / TX_SLOT_BITS)

#endif /* CONFIG_SHARED_H */
