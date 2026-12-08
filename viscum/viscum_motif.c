/* ============================================================
 * viscum_motif.c - Causal streaming motif detection (see .h)
 * ============================================================ */

#include <string.h>
#include "viscum_motif.h"

_Static_assert(VISCUM_PEAK_CONFIRM == 2u, "VISCUM_PEAK_CONFIRM: the peak rule of viscum_motif_update compares the next two samples (viscum_config.h)");

/* ---------------- Motif store ---------------- */

/* Close the motif at buffer index m; samples from m on start the next. */
static void close_motif(viscum_motif_detector_t *det, uint32_t m)
{
    const viscum_sample_t *s = det->buf;
    viscum_motif_t *out = &det->motifs[det->head];
    float duration = s[m].t - s[0].t;

    /* --- Store the duration and the shape --- */
    out->duration = duration;
    viscum_motif_resample(s, m + 1u, out->shape, VISCUM_MOTIF_POINTS);
    out->shape[VISCUM_MOTIF_POINTS - 1u] = s[m].p;   /* exact end: the last resampled time may round off */

    det->head = (det->head + 1u) % det->cap;
    if (det->count < det->cap) {
        det->count++;
    }

    /* --- Start the new motif at sample m --- */
    det->n_buf -= m;
    (void)memmove(det->buf, &det->buf[m], det->n_buf * sizeof(det->buf[0]));
}

const viscum_motif_t *viscum_motif_at(const viscum_motif_detector_t *det, uint32_t i)
{
    if (i >= det->count) {
        return NULL;
    }
    uint32_t first = (det->count < det->cap) ? 0u : det->head;  /* oldest motif */
    return &det->motifs[(first + i) % det->cap];
}

uint32_t viscum_motif_count(const viscum_motif_detector_t *det)
{
    return det->count;
}

uint32_t viscum_motif_progress(const viscum_motif_detector_t *det, const viscum_sample_t **samples)
{
    *samples = det->buf;
    return det->n_buf;
}

/* ---------------- Core streaming update ---------------- */

bool viscum_motif_update(viscum_motif_detector_t *det, float t, float p, uint32_t *lag)
{
    /* --- Cut if the buffer is full, append the point --- */
    bool full = (det->n_buf == det->buf_cap);
    if (full) {
        close_motif(det, det->n_buf - 1u);
    }
    det->buf[det->n_buf].t = t;
    det->buf[det->n_buf].p = p;
    det->n_buf++;
    if (full) {
        if (lag != NULL) {
            *lag = 1u;
        }
        return true;
    }

    /* --- Peak VISCUM_PEAK_CONFIRM points ago --- */
    uint32_t n = det->n_buf;
    if (n >= VISCUM_MOTIF_MIN_SAMPLES) {
        uint32_t m = n - 1u - VISCUM_PEAK_CONFIRM;    /* candidate */
        const viscum_sample_t *s = det->buf;
        bool peak = s[m].p > det->cfg.peak_thr && s[m].p >= s[m - 1u].p && s[m].p > s[m + 1u].p && s[m].p > s[m + 2u].p && (!det->has_peak || s[m].t - det->t_peak >= det->cfg.refractory);
        if (peak) {
            det->t_peak   = s[m].t;
            det->has_peak = true;
            close_motif(det, m);
            if (lag != NULL) {
                *lag = VISCUM_PEAK_CONFIRM;
            }
            return true;
        }
    }

    /* --- Cut after max_dur without a peak --- */
    if (n >= 2u && det->buf[n - 1u].t - det->buf[0].t >= det->cfg.max_dur) {
        close_motif(det, n - 1u);
        if (lag != NULL) {
            *lag = 0u;
        }
        return true;
    }
    return false;
}

/* ---------------- Motif geometry ---------------- */

void viscum_motif_resample(const viscum_sample_t *s, uint32_t n, float *out, uint32_t n_out)
{
    float span = s[n - 1u].t - s[0].t;
    uint32_t j = 0u;
    for (uint32_t k = 0u; k < n_out; k++) {
        float t = (n_out > 1u) ? s[0].t + span * (float)k / (float)(n_out - 1u) : s[0].t;

        /* Segment [j, j + 1] holding t */
        while (j + 2u < n && s[j + 1u].t <= t) {
            j++;
        }
        if (j + 1u >= n) {
            out[k] = s[j].p;    /* single sample */
            continue;
        }

        float dt = s[j + 1u].t - s[j].t;
        float u  = (dt > 0.0f) ? (t - s[j].t) / dt : 0.0f;
        u = (u < 0.0f) ? 0.0f : (u > 1.0f) ? 1.0f : u;
        out[k] = s[j].p + u * (s[j + 1u].p - s[j].p);
    }
}

/* Time step between two shape points. */
static float motif_step(const viscum_motif_t *m)
{
    return m->duration / (float)(VISCUM_MOTIF_POINTS - 1u);
}

/* Position of tau in shape points, saturated to [0, POINTS - 1] (0 for a zero or NaN step). */
static float motif_pos(float tau, float step)
{
    if (!(step > 0.0f) || tau <= 0.0f) {
        return 0.0f;
    }
    float pos = tau / step;
    return (pos < (float)(VISCUM_MOTIF_POINTS - 1u)) ? pos : (float)(VISCUM_MOTIF_POINTS - 1u);
}

float viscum_motif_value(const viscum_motif_t *m, float tau)
{
    float pos = motif_pos(tau, motif_step(m));
    uint32_t k = (uint32_t)pos;
    float u = pos - (float)k;
    return (u > 0.0f) ? m->shape[k] + u * (m->shape[k + 1u] - m->shape[k]) : m->shape[k];
}

float viscum_motif_primitive(const viscum_motif_t *m, const float *cum, float tau)
{
    /* Full intervals before tau, plus the trapezoid of the partial one */
    float step = motif_step(m);
    float pos = motif_pos(tau, step);
    uint32_t full = (uint32_t)pos;
    float u = pos - (float)full;
    float area = cum[full];
    if (u > 0.0f) {
        float p_end = m->shape[full] + u * (m->shape[full + 1u] - m->shape[full]);
        area += 0.5f * (m->shape[full] + p_end) * u * step;
    }
    return area;
}

void viscum_motif_cumulate(const viscum_motif_t *m, float *cum)
{
    float step = motif_step(m);
    cum[0] = 0.0f;
    for (uint32_t k = 0u; k + 1u < VISCUM_MOTIF_POINTS; k++) {
        cum[k + 1u] = cum[k] + 0.5f * (m->shape[k] + m->shape[k + 1u]) * step;
    }
}

/* ---------------- Lifecycle ---------------- */

bool viscum_motif_init(viscum_motif_detector_t *det, const viscum_motif_cfg_t *cfg, viscum_motif_t *motifs, uint32_t n_motifs, viscum_sample_t *samples, uint32_t n_samples)
{
    /* --- Check the arguments --- */
    if (det == NULL || cfg == NULL || motifs == NULL || n_motifs == 0u || samples == NULL || n_samples < VISCUM_MOTIF_MIN_SAMPLES || !(cfg->max_dur > 0.0f)) {
        return false;
    }

    /* --- Reset the detector on the caller storage --- */
    (void)memset(det, 0, sizeof(*det));
    det->cfg     = *cfg;
    det->motifs  = motifs;
    det->cap     = n_motifs;
    det->buf     = samples;
    det->buf_cap = n_samples;
    return true;
}
