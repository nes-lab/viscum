/* ============================================================
 * viscum_motif.h - Causal streaming motif detection
 *
 * Used on-device and in training.
 * Points (t, p) fed one by one cut the trace into motifs.
 * A motif ends:
 *  - at a peak (the new motif starts there): a sample above peak_thr, >= the previous one, > the VISCUM_PEAK_CONFIRM next ones (on a plateau, its last point), and >= refractory after the previous peak (cuts do not restart the refractory);
 *  - after max_dur without a peak (new motif starts at the last sample).
 * A closed motif = duration + shape (VISCUM_MOTIF_POINTS equally spaced values; first = start, last = end = next motif start).
 *
 * Caller storage: a ring buffer of closed motifs and a buffer of the samples of the motif in progress.
 * O(1) per point (O(motif samples) on a cut), no dynamic allocation.
 * ============================================================ */

#ifndef VISCUM_MOTIF_H
#define VISCUM_MOTIF_H

#include <stdint.h>
#include <stdbool.h>

#include "viscum_config.h"

/* ---------------- Configuration ---------------- */

typedef struct {
    float peak_thr;       /* min peak value (value units)               */
    float max_dur;        /* max motif duration without a peak (s)      */
    float refractory;     /* min time between two peaks (s)             */
} viscum_motif_cfg_t;

/* ---------------- Motifs and samples ---------------- */

typedef struct {
    float duration;
    float shape[VISCUM_MOTIF_POINTS];
} viscum_motif_t;

typedef struct {
    float t;
    float p;
} viscum_sample_t;

typedef struct {
    viscum_motif_cfg_t cfg;
    viscum_motif_t    *motifs;  /* closed motifs (ring buffer)            */
    uint32_t           cap;
    uint32_t           head;    /* next write index                       */
    uint32_t           count;   /* number of stored motifs                */
    viscum_sample_t   *buf;     /* motif in progress, [0] = its start     */
    uint32_t           buf_cap;
    uint32_t           n_buf;
    float              t_peak;  /* last peak time                         */
    bool               has_peak;
} viscum_motif_detector_t;

/* ---------------- API ---------------- */

/* Set up the detector on buffers owned by the caller:
 *  - motifs: keeps the last n_motifs closed motifs; once full, each new motif overwrites the oldest one;
 *  - samples: holds the samples of the motif being built.
 *    If it fills up, the motif is closed early.
 *    Needs n_samples >= VISCUM_MOTIF_MIN_SAMPLES.
 * Returns false if an argument is invalid. */
bool viscum_motif_init(viscum_motif_detector_t *det, const viscum_motif_cfg_t *cfg, viscum_motif_t *motifs, uint32_t n_motifs, viscum_sample_t *samples, uint32_t n_samples);

/* Add the sample (t, p).
 * Returns true if this closed a motif.
 * If lag is not NULL, *lag receives how many samples arrived after the end of the closed motif.
 * That is VISCUM_PEAK_CONFIRM if a peak closed it, 1 if the sample buffer was full, and 0 if max_dur was reached. */
bool viscum_motif_update(viscum_motif_detector_t *det, float t, float p, uint32_t *lag);

/* Number of closed motifs currently stored. */
uint32_t viscum_motif_count(const viscum_motif_detector_t *det);

/* Stored motif number i, from 0 (oldest).
 * NULL if i >= count. */
const viscum_motif_t *viscum_motif_at(const viscum_motif_detector_t *det, uint32_t i);

/* Samples of the motif being built, oldest first.
 * Points *samples at them and returns how many there are. */
uint32_t viscum_motif_progress(const viscum_motif_detector_t *det, const viscum_sample_t **samples);

/* Linearly interpolate the n samples s (n >= 1) at n_out evenly spaced times from s[0].t to s[n-1].t.
 * Writes the values to out. */
void viscum_motif_resample(const viscum_sample_t *s, uint32_t n, float *out, uint32_t n_out);

/* Value of the motif tau seconds after its start, interpolated from its shape.
 * Before the start it returns the first value; after the end, the last value. */
float viscum_motif_value(const viscum_motif_t *m, float tau);

/* Precompute for viscum_motif_primitive: cum[k] is the area under the shape from its start to shape point k (trapezoidal rule).
 * cum holds VISCUM_MOTIF_POINTS values. */
void  viscum_motif_cumulate(const viscum_motif_t *m, float *cum);

/* Area under the motif from its start to tau (the energy, if p is a power), computed in O(1) from cum.
 * tau is clamped to the motif. */
float viscum_motif_primitive(const viscum_motif_t *m, const float *cum, float tau);

#endif /* VISCUM_MOTIF_H */
