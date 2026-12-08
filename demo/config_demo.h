/* ============================================================
 * config_demo.h - Settings of the minimal demo (standalone: no energy environment, no eval/shared/config_shared.h)
 *  1. Settings: free choices.
 *  2. Fixed constants: derived sizes.
 * ============================================================ */

#ifndef CONFIG_DEMO_H
#define CONFIG_DEMO_H

#include <stdint.h>

/* ============================================================
 * 1. SETTINGS
 * ============================================================ */

/* ---------------- Power source (read_power) ---------------- */
#define POWER_MEAN          50.0f        /* sinusoid mean                 */
#define POWER_AMPLITUDE     40.0f        /* sinusoid amplitude            */
#define POWER_PERIOD        1.0f         /* sinusoid period (s)           */
#define SAMPLE_PERIOD       0.01f        /* one point every (s)           */

/* ---------------- Timeline ---------------- */
#define TRAIN_DURATION      60.0f        /* training on [0, TRAIN_DURATION) (s) */
#define RUN_DURATION        10.0f        /* then prediction on the next RUN_DURATION (s) */
#define PREDICT_PERIOD      0.7f         /* one prediction every (s)      */

/* ---------------- Model ---------------- */
#define PEAK_THRESHOLD      70.0f        /* min peak value of a motif     */
#define MOTIF_MAX_DUR       2.0f         /* motifs without peak are cut after (s) */
#define PEAK_REFRACTORY     0.3f         /* min time between two peaks (s) */
#define N_REGIMES           4u
#define N_EXEMPLARS         4u           /* exemplars per regime          */
#define DURATION_WEIGHT     1.0f         /* duration vs shape in the clustering */
#define HIST_ORDER          2u
#define NGRAM_MIN_OBS       5u           /* the back-off skips rarer contexts */
#define PREFIX_SIGMA        10.0f        /* prefix likelihood scale (value units) */
#define OFFSET_TAU          0.2f         /* time constant of the convergence to the mean value (s), 0: none */
#define N_SAMPLES           64u          /* sampled paths per prediction (power of 2) */
#define RNG_SEED            18u

/* ---------------- Storage ---------------- */
#define TRAIN_MOTIFS        1024u        /* training motifs, at least TRAIN_DURATION / POWER_PERIOD */
#define NGRAM_CAPACITY      256u         /* n-gram table of the model     */
#define NGRAM_WORK_CAPACITY 1024u        /* counting of the training n-grams */
#define RUNTIME_MOTIFS      8u           /* closed motifs, >= HIST_ORDER  */
#define MOTIF_SAMPLES       256u         /* motif in progress, >= MOTIF_MAX_DUR / SAMPLE_PERIOD + 3 */

/* ---------------- Prediction ---------------- */
#define HORIZON_VALUES      {0.25f, 0.5f, 1.0f}       /* (s), non-decreasing */
#define LEVEL_VALUES        {0.1f, 0.5f, 0.9f}        /* quantile levels, non-decreasing */

/* ============================================================
 * 2. FIXED CONSTANTS
 * ============================================================ */

/* Number of values of a list initialiser {a, b, ...} (copy of the COUNT_OF of config_shared.h, which needs an energy environment). */
#define COUNT_OF(values)    ((uint32_t)(sizeof((float[])values) / sizeof(float)))

#define N_HORIZONS          COUNT_OF(HORIZON_VALUES)
#define N_LEVELS            COUNT_OF(LEVEL_VALUES)

#endif /* CONFIG_DEMO_H */
