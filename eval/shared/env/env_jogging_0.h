/* ============================================================
 * env_jogging_0.h - Energy environment jogging_0 (trace eval/data/jogging_0.csv)
 *
 * Tuned settings (eval/host/tune/tune.py rewrites the #define values).
 * Every env header defines the same names; one is included (ENV_HEADER).
 * ============================================================ */

#ifndef ENV_H
#define ENV_H

/* ---------------- Training (host): tuned by eval/host/tune/tune.py ---------------- */
#define PEAK_QUANTILE       0.935f       /* peak threshold: quantile of the training values */
#define MOTIF_MAX_DUR       1.0f         /* motifs without peak are cut after (s) */
#define N_REGIMES           12u          /* <= VISCUM_NGRAM_COMPACT_MAX_LABEL: compact n-gram table */
#define N_EXEMPLARS         8u           /* exemplars per regime          */
#define HIST_ORDER          4u
#define NGRAM_MIN_OBS       10u          /* rarer contexts are skipped by the back-off */
#define PREFIX_SIGMA        10.0f        /* prefix likelihood scale (scaled units, uW) */
#define OFFSET_TAU          0.2f         /* time constant of the convergence to the mean value (s), 0: none */
#define N_SAMPLES           16u          /* sampled paths per prediction (Sobol points: power of 2) */

#endif /* ENV_H */
