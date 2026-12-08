/* ============================================================
 * trace.h - Recorded trace (host only)
 *
 * "t p" CSV file; times relative to the first sample, in double for precision on long traces.
 * trace_input_load reorders the trace into blocks (training first); nothing (motifs, histories, ground truth) crosses a block junction.
 * ============================================================ */

#ifndef TRACE_H
#define TRACE_H

#include <stdint.h>
#include <stdbool.h>

typedef struct {
    double  *t;                     /* increasing, one period across each block junction */
    float   *p;                     /* true values: ground truth and harvest */
    uint8_t *off;                   /* sensor state per sample (TRACE_*); NULL: all read */
    uint32_t n;
    /* --- Blocks (trace_input_load); NULL: one block, recorded times t --- */
    uint32_t *first;                /* block start of each sample */
    double   *t_rec;                /* recorded time of each sample (s) */
    /* --- Test part resampled (--jitter); NULL / 0: none --- */
    double   *t_clean;              /* unperturbed samples: the ground truth */
    float    *p_clean;
    uint32_t *first_clean;          /* block start of each clean sample */
    uint32_t *clean_at;             /* last clean sample at or before each sample, same block */
    uint32_t  n_clean;
    double    period_nominal;       /* training sampling period (s); 0: measured */
    uint32_t  read_step;            /* one test sample read in read_step; 0 or 1: all */
} trace_t;

/* Sensor state of a sample (trace_t.off). */
enum {
    TRACE_READ = 0u,                /* measurement delivered */
    TRACE_LOST,                     /* lost in a sensor outage */
    TRACE_SKIPPED                   /* not read (read_step) */
};

/* Load a "t p" CSV (space/comma/semicolon/tab separated, bad lines skipped), values times scale, first warmup seconds dropped. */
bool   trace_load(trace_t *tr, const char *path, double scale, double warmup);

/* Free the trace. */
void   trace_free(trace_t *tr);

/* True value of sample i; false beyond the end. */
bool   trace_read(const trace_t *tr, uint32_t i, float *t, float *p);

/* Sample i as delivered: true value, or NAN if skipped or lost; false beyond the end. */
bool   trace_observe(const trace_t *tr, uint32_t i, float *t, float *p);

/* Trace command-line input: file, scale, --resample and the test-part perturbations of the robustness sweeps. */
typedef struct {
    const char *file;
    double      scale;
    double      resample;               /* resampling period (s); 0: as recorded */
    double      sample_rate;            /* share of test samples read (1 / integer) */
    double      jitter;                 /* std / mean of test sampling intervals; 0: none */
    double      outage_share;           /* share of read test samples lost; 0: none */
    double      outage_duration;        /* mean outage (s); NAN: not set */
    uint32_t    n_pos;                  /* positional arguments read */
} trace_input_t;

/* Result of trace_input_parse. */
typedef enum {
    TRACE_ARG_TAKEN = 0,                /* read into the input */
    TRACE_ARG_OTHER,                    /* another option ("--..."), for the caller */
    TRACE_ARG_INVALID                   /* extra positional or out of range */
} trace_arg_t;

/* Set the defaults (config_host.h), no perturbation. */
void   trace_input_default(trace_input_t *in);

/* Parse one argument: positional (file, then scale) or a trace option. */
trace_arg_t trace_input_parse(trace_input_t *in, const char *arg);

/* True if the test part is perturbed (robustness sweeps). */
bool   trace_input_perturbed(const trace_input_t *in);

/* Print the usage lines with defaults. */
void   trace_input_usage(void);

/* Load the input trace and split it:
 *  1. trace_load (drop WARMUP_TIME), resample if in->resample > 0 (linear interpolation);
 *  2. cut into SPLIT_BLOCK blocks; per group of SPLIT_GROUP, draw SPLIT_TEST test and SPLIT_VALID validation blocks (SPLIT_SEED);
 *  3. reorder: training part [0, *n_train) (training + validation blocks), then test part (valid: validation blocks replace it);
 *  4. perturb the test part only: --jitter resamples it on an irregular clock (ground truth stays on recorded samples), --sample-rate marks skipped samples, --outage-share draws outages (two-state Markov chain, restarted per block); *n_off read samples lost.
 * Frees the trace on failure. */
bool   trace_input_load(const trace_input_t *in, bool valid, trace_t *tr, uint32_t *n_train, uint32_t *n_off);

/* First sample of the block of sample i. */
uint32_t trace_block_first(const trace_t *tr, uint32_t i);

/* True once SPLIT_WARMUP s of its block precede sample i (scorable). */
bool   trace_block_warm(const trace_t *tr, uint32_t i);

/* End (exclusive) of the block of sample i. */
uint32_t trace_block_end(const trace_t *tr, uint32_t i);

/* Samples of [first, n) read by the sensor (lost ones included). */
uint32_t trace_reads(const trace_t *tr, uint32_t first);

/* Recorded time of sample i (s). */
double trace_time_recorded(const trace_t *tr, uint32_t i);

/* Mean sampling period (of the training part if resampled). */
double trace_period(const trace_t *tr);

/* Mean value of samples [0, n). */
double trace_mean(const trace_t *tr, uint32_t n);

/* Min and max of samples [0, n), n >= 1. */
void   trace_range(const trace_t *tr, uint32_t n, float *lo, float *hi);

/* Ground truth at horizon from sample i: value (linear interpolation) and integral (trapezoids), on unperturbed samples.
 * False if past the end of the block. */
bool   trace_truth(const trace_t *tr, uint32_t i, float horizon, float *p_true, float *acc_true);

#endif /* TRACE_H */
