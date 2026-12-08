/* ============================================================
 * viscum_config.h - Constants of the Viscum library
 *
 *  1. Settings: overridable at build time (-DNAME=value, e.g. viscum_model_flags.cmake); the exported model checks those it depends on.
 *  2. Fixed constants: tied to the code (layout, encodings, tables); changing one alone breaks the library.
 * ============================================================ */

#ifndef VISCUM_CONFIG_H
#define VISCUM_CONFIG_H

#include <stdint.h>

/* ============================================================
 * 1. SETTINGS (overridable)
 * ============================================================ */

/* ---------------- Motifs ---------------- */
#ifndef VISCUM_MOTIF_POINTS
#define VISCUM_MOTIF_POINTS         16u     /* shape points of a motif */
#endif

/* ---------------- Regimes ---------------- */
#ifndef VISCUM_MAX_REGIMES
#define VISCUM_MAX_REGIMES          16u
#endif
#ifndef VISCUM_MAX_EXEMPLARS
#define VISCUM_MAX_EXEMPLARS        384u    /* exemplars of all the regimes */
#endif

/* ---------------- N-grams ---------------- */
#ifndef VISCUM_NGRAM_MAX_ORDER
#define VISCUM_NGRAM_MAX_ORDER      8u      /* max history length */
#endif

/* ---------------- Training (offline) ---------------- */
#ifndef VISCUM_KMEANS_ITERS
#define VISCUM_KMEANS_ITERS         50u
#endif
#ifndef VISCUM_KMEDOIDS_ITERS
#define VISCUM_KMEDOIDS_ITERS       20u
#endif
#ifndef VISCUM_NGRAM_MAX_LOAD
#define VISCUM_NGRAM_MAX_LOAD       0.7f    /* max fill of the on-device n-gram table */
#endif

/* ---------------- Prediction ---------------- */
#ifndef VISCUM_PRED_MAX_DEPTH
#define VISCUM_PRED_MAX_DEPTH       512u    /* max motifs in a predicted path */
#endif
#ifndef VISCUM_PRED_MAX_SAMPLES
#define VISCUM_PRED_MAX_SAMPLES     256u    /* max paths per prediction, <= 2^VISCUM_SOBOL_BITS */
#endif
#ifndef VISCUM_PREFIX_POINTS
#define VISCUM_PREFIX_POINTS        10u     /* points of the motif in progress matched to exemplars */
#endif
/* Exemplars less likely than exp(-CUTOFF) times the closest one get no weight (below the float rounding of the total). */
#ifndef VISCUM_POSTERIOR_CUTOFF
#define VISCUM_POSTERIOR_CUTOFF     32.0f
#endif

/* Observation residual: quantiles at equally spaced levels 0..1. */
#ifndef VISCUM_RESID_POINTS
#define VISCUM_RESID_POINTS         17u
#endif

/* Quantiles: sort instead of selecting when there are few points and many levels (sorting beats selecting nearly every order statistic). */
#ifndef VISCUM_QUANTILE_SORT_MAX_POINTS
#define VISCUM_QUANTILE_SORT_MAX_POINTS        128u
#endif
#ifndef VISCUM_QUANTILE_SORT_POINTS_PER_LEVEL
#define VISCUM_QUANTILE_SORT_POINTS_PER_LEVEL  4u
#endif

/* ============================================================
 * 2. FIXED CONSTANTS (not overridable)
 * ============================================================ */

/* ---------------- Motif detection ---------------- */
/* Samples confirming a peak (viscum_motif.h). */
#define VISCUM_PEAK_CONFIRM         2u
/* Smallest motif buffer: start, peak candidate, confirming samples. */
#define VISCUM_MOTIF_MIN_SAMPLES    (VISCUM_PEAK_CONFIRM + 2u)

/* ---------------- Regime features ---------------- */
/* Duration, then the shape points. */
#define VISCUM_FEAT_DIM             (1u + VISCUM_MOTIF_POINTS)

/* ---------------- Training ---------------- */
/* Exemplars and compact n-gram counts are stored on 8 bits. */
#define VISCUM_QUANT_MAX            UINT8_MAX
/* K-means init: end-value nudge breaking ties of equal durations. */
#define VISCUM_KMEANS_INIT_NUDGE    1e-3f

/* ---------------- Compact n-gram table ---------------- */
/* 16-bit keys, one label per nibble (0 = none; MAX_LABEL is also the mask). */
#define VISCUM_NGRAM_COMPACT_LABEL_BITS  4u
#define VISCUM_NGRAM_COMPACT_MAX_LABEL   ((1u << VISCUM_NGRAM_COMPACT_LABEL_BITS) - 1u)
#define VISCUM_NGRAM_COMPACT_MAX_ORDER   (16u / VISCUM_NGRAM_COMPACT_LABEL_BITS)

/* ---------------- Hash (FNV-1a, 32 bits) ---------------- */
#define VISCUM_HASH_INIT            2166136261u   /* offset basis */
#define VISCUM_HASH_PRIME           16777619u

/* ---------------- Random numbers ---------------- */
/* xorshift32 (Marsaglia): shifts of the (13, 17, 5) triple. */
#define VISCUM_XORSHIFT_A           13u
#define VISCUM_XORSHIFT_B           17u
#define VISCUM_XORSHIFT_C           5u

/* Random stream init: seed, path and stream spread by odd multipliers, mixed by the murmur3 finaliser.
 * VISCUM_GOLDEN_GAMMA (2^32 / golden ratio) also replaces a zero state, which xorshift cannot leave. */
#define VISCUM_GOLDEN_GAMMA         0x9E3779B9u
#define VISCUM_MURMUR3_C1           0x85EBCA6Bu
#define VISCUM_MURMUR3_C2           0xC2B2AE35u
#define VISCUM_MURMUR3_SHIFT_A      16u
#define VISCUM_MURMUR3_SHIFT_B      13u

/* Stream ids: path xorshift, Sobol digital shift. */
#define VISCUM_STREAM_PATH          0u
#define VISCUM_STREAM_SOBOL_SHIFT   1u

/* Uniform in [0, 1): high bits of a 32-bit draw (exact in a float). */
#define VISCUM_UNIFORM_BITS         24u

/* ---------------- Sobol sequence ---------------- */
/* Direction number table (viscum_prediction.c): one row per dimension (later draws use xorshift), one entry per path index bit.
 * Checked at build time. */
#define VISCUM_SOBOL_DIMS           32u
#define VISCUM_SOBOL_BITS           16u

/* ---------------- Prediction buffers ---------------- */
/* Floats of one quantity of every path at every horizon. */
#define VISCUM_PRED_PATH_FLOATS(n_samples, n_horizons) \
    ((n_samples) * (n_horizons))

/* Work floats of a prediction: value and accumulated value points, then one chained-level weight per horizon. */
#define VISCUM_PRED_WORK_FLOATS(n_samples, n_horizons) \
    (2u * VISCUM_PRED_PATH_FLOATS(n_samples, n_horizons) + (n_horizons))

/* Scratch bytes of a one-horizon prediction: work buffer plus the posterior and Sobol point on the stack.
 * The stack buffer is sized by VISCUM_MAX_EXEMPLARS: build the device with the model value. */
#define VISCUM_PRED_SCRATCH_BYTES(n_samples, n_exemplars) \
    ((VISCUM_PRED_WORK_FLOATS(n_samples, 1u) + (n_exemplars)) * sizeof(float) \
     + VISCUM_SOBOL_DIMS * sizeof(uint32_t))

/* ---------------- Checks ---------------- */
#if VISCUM_PRED_MAX_SAMPLES > (1u << VISCUM_SOBOL_BITS)
#error "VISCUM_PRED_MAX_SAMPLES exceeds the Sobol table (2^VISCUM_SOBOL_BITS points)"
#endif
#if VISCUM_RESID_POINTS < 2u
#error "VISCUM_RESID_POINTS must be at least 2 (levels from 0 to 1)"
#endif
#if VISCUM_MAX_REGIMES > UINT8_MAX
#error "VISCUM_MAX_REGIMES must fit the 8-bit regime labels"
#endif

#endif /* VISCUM_CONFIG_H */
