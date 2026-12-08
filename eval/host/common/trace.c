/* ============================================================
 * trace.c - Recorded trace (host only)
 * ============================================================ */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "config_host.h"
#include "trace.h"
#include "viscum_prediction.h"      /* viscum_rng_uniform */

/* Bounds of the outage, sampling and split settings; non-zero xorshift seeds */
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpedantic"     /* floating constants in a static assertion */
_Static_assert(OUTAGE_SHARE_MAX > 0.0 && OUTAGE_SHARE_MAX < 1.0 && OUTAGE_DURATION_MIN > 0.0,
               "OUTAGE_SHARE_MAX in (0, 1), OUTAGE_DURATION_MIN > 0 (config_host.h)");
_Static_assert(SPLIT_BLOCK > 0.0 && SPLIT_WARMUP >= 0.0 && SPLIT_WARMUP < SPLIT_BLOCK, "SPLIT_BLOCK > 0, SPLIT_WARMUP in [0, SPLIT_BLOCK) (config_host.h)");
_Static_assert(SAMPLING_RATE_MIN > 0.0 && SAMPLING_RATE_MIN <= 1.0 && SAMPLING_JITTER_MAX >= 0.0 && SAMPLING_JITTER_MAX < 0.57735,
               "SAMPLING_RATE_MIN in (0, 1], SAMPLING_JITTER_MAX in [0, 1 / sqrt(3)): positive intervals (config_host.h)");
#pragma GCC diagnostic pop
_Static_assert(OUTAGE_SEED != 0u, "OUTAGE_SEED: non-zero xorshift state (config_host.h)");
_Static_assert(JITTER_SEED != 0u, "JITTER_SEED: non-zero xorshift state (config_host.h)");
_Static_assert(SPLIT_TEST > 0u && SPLIT_VALID > 0u && SPLIT_TEST + SPLIT_VALID < SPLIT_GROUP && SPLIT_GROUP <= UINT8_MAX,
               "SPLIT_TEST, SPLIT_VALID: positive, training blocks left in a group of at most 255 (config_host.h)");
_Static_assert(SPLIT_SEED != 0u, "SPLIT_SEED: non-zero xorshift state (config_host.h)");

/* Append one sample, growing the buffers geometrically. */
static bool trace_append(trace_t *tr, uint32_t *cap, double t, float p)
{
    if (tr->n == *cap) {
        uint32_t new_cap = (*cap == 0u) ? TRACE_INIT_CAPACITY : 2u * *cap;
        double *nt = realloc(tr->t, new_cap * sizeof(*nt));
        if (nt == NULL) {
            return false;
        }
        tr->t = nt;
        float *np = realloc(tr->p, new_cap * sizeof(*np));
        if (np == NULL) {
            return false;
        }
        tr->p = np;
        *cap = new_cap;
    }
    tr->t[tr->n] = t;
    tr->p[tr->n] = p;
    tr->n++;
    return true;
}

bool trace_load(trace_t *tr, const char *path, double scale, double warmup)
{
    (void)memset(tr, 0, sizeof(*tr));
    FILE *f = fopen(path, "r");
    if (f == NULL) {
        fprintf(stderr, "cannot open %s\n", path);
        return false;
    }

    /* --- Read the samples --- */
    uint32_t cap = 0u;
    char line[TRACE_LINE_MAX];
    while (fgets(line, sizeof(line), f) != NULL) {
        if (line[0] == '#') {
            continue;  /* comment line */
        }

        /* Commas/semicolons to spaces, parse "t p" (skip bad lines) */
        for (char *c = line; *c != '\0'; c++) {
            if (*c == ',' || *c == ';') {
                *c = ' ';
            }
        }
        double t, p;
        if (sscanf(line, "%lf %lf", &t, &p) != 2 || isnan(p)) {
            continue;
        }

        if (!trace_append(tr, &cap, t, (float)(p * scale))) {
            fprintf(stderr, "out of memory\n");
            fclose(f);
            trace_free(tr);
            return false;
        }
    }
    fclose(f);

    /* --- Drop the warm-up samples --- */
    uint32_t first = 0u;
    while (first < tr->n && tr->t[first] - tr->t[0] < warmup) {
        first++;
    }
    tr->n -= first;
    if (tr->n < 2u) {
        fprintf(stderr, "%s: not enough samples\n", path);
        trace_free(tr);
        return false;
    }
    (void)memmove(tr->t, tr->t + first, tr->n * sizeof(*tr->t));
    (void)memmove(tr->p, tr->p + first, tr->n * sizeof(*tr->p));

    /* --- Make the times relative to the first sample --- */
    for (uint32_t i = tr->n; i-- > 0u;) {  /* backwards: t[0] changed last */
        tr->t[i] -= tr->t[0];
    }
    return true;
}

/* Resample on the uniform grid k * period (linear interpolation, no averaging), like a sensor read every period.
 * No-op if period <= 0. */
static bool trace_resample(trace_t *tr, double period)
{
    if (period <= 0.0) {
        return true;  /* no-op */
    }

    /* --- Allocate: instants k * period up to the last sample --- */
    uint32_t n = (uint32_t)floor(tr->t[tr->n - 1u] / period + (double)TIME_EPS) + 1u;
    if (n < 2u) {
        fprintf(stderr, "resampling period %.6g s longer than the trace\n", period);
        return false;
    }
    double *t = malloc(n * sizeof(*t));
    float  *p = malloc(n * sizeof(*p));
    if (t == NULL || p == NULL) {
        fprintf(stderr, "out of memory\n");
        free(t);
        free(p);
        return false;
    }

    /* --- Interpolate each instant within its interval [k, k + 1] --- */
    uint32_t k = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        double ti = (double)i * period;
        while (k + 2u < tr->n && tr->t[k + 1u] <= ti) {
            k++;
        }
        double dt = tr->t[k + 1u] - tr->t[k];
        double u  = (dt > 0.0) ? (ti - tr->t[k]) / dt : 0.0;
        u = (u < 0.0) ? 0.0 : ((u > 1.0) ? 1.0 : u);  /* rounding past the end */
        t[i] = ti;
        p[i] = (float)((double)tr->p[k] + u * ((double)tr->p[k + 1u] - (double)tr->p[k]));
    }

    /* --- Replace the buffers of the trace --- */
    free(tr->t);
    free(tr->p);
    tr->t = t;
    tr->p = p;
    tr->n = n;
    return true;
}

void trace_input_default(trace_input_t *in)
{
    in->file     = DEFAULT_TRACE_FILE;
    in->scale    = DEFAULT_SCALE;
    in->resample = DEFAULT_RESAMPLE;
    in->sample_rate = 1.0;
    in->jitter   = 0.0;
    in->outage_share    = 0.0;
    in->outage_duration = NAN;
    in->n_pos    = 0u;
}

/* Parse "<prefix><value>" into *v: OTHER if no prefix, INVALID if outside [lo, hi], else TAKEN. */
static trace_arg_t parse_value(const char *arg, const char *prefix, double lo, double hi, double *v)
{
    size_t len = strlen(prefix);
    if (strncmp(arg, prefix, len) != 0) {
        return TRACE_ARG_OTHER;
    }
    char *end;
    *v = strtod(arg + len, &end);
    return (end != arg + len && *end == '\0' && *v >= lo && *v <= hi) ? TRACE_ARG_TAKEN : TRACE_ARG_INVALID;
}

trace_arg_t trace_input_parse(trace_input_t *in, const char *arg)
{
    static const char RESAMPLE[] = "--resample=";
    if (strncmp(arg, RESAMPLE, sizeof(RESAMPLE) - 1u) == 0) {
        in->resample = atof(arg + sizeof(RESAMPLE) - 1u);
        return (in->resample >= 0.0) ? TRACE_ARG_TAKEN : TRACE_ARG_INVALID;
    }

    /* Perturbations of the test part */
    const struct { const char *prefix; double lo, hi; double *v; } VALUES[] = {
        { "--sample-rate=",    SAMPLING_RATE_MIN, 1.0,                 &in->sample_rate },
        { "--jitter=",         0.0,               SAMPLING_JITTER_MAX, &in->jitter },
        { "--outage-share=",   0.0,               OUTAGE_SHARE_MAX,    &in->outage_share },
        { "--outage-duration=", OUTAGE_DURATION_MIN, SPLIT_BLOCK,      &in->outage_duration },
    };
    for (uint32_t k = 0u; k < sizeof(VALUES) / sizeof(VALUES[0]); k++) {
        trace_arg_t r = parse_value(arg, VALUES[k].prefix, VALUES[k].lo, VALUES[k].hi, VALUES[k].v);
        if (r != TRACE_ARG_OTHER) {
            return r;
        }
    }
    if (strncmp(arg, "--", 2) == 0) {
        return TRACE_ARG_OTHER;
    }
    switch (in->n_pos++) {
    case 0u: in->file  = arg;       return TRACE_ARG_TAKEN;
    case 1u: in->scale = atof(arg); return TRACE_ARG_TAKEN;
    default: return TRACE_ARG_INVALID;
    }
}

bool trace_input_perturbed(const trace_input_t *in)
{
    return in->sample_rate != 1.0 || in->jitter != 0.0 || in->outage_share > 0.0;
}

void trace_input_usage(void)
{
    printf("  trace.csv          trace file (default: %s)\n"
           "  scale              scale factor of the values (default: %.4g)\n"
           "  --resample=S       resample the trace every S s (linear interpolation);\n"
           "                     0: as recorded (default: %.3g)\n"
           "Perturbations of the test part (every predictor trained on the training part as\n"
           "recorded; the ground truth stays as recorded):\n"
           "  --sample-rate=F    the sensor reads one sample in 1 / F (a whole number),\n"
           "                     F in [%g, 1]; the others are not delivered (default: 1)\n"
           "  --jitter=X         sampling intervals of relative std X (uniform), X in [0, %g]\n"
           "                     (default: 0)\n"
           "  --outage-share=L   share of the samples read lost in sensor outages, L in [0, %g]\n"
           "                     (default: 0, none)\n"
           "  --outage-duration=D mean outage (s), D in [%g, %g]; needed by --outage-share\n",
           DEFAULT_TRACE_FILE, DEFAULT_SCALE, DEFAULT_RESAMPLE, SAMPLING_RATE_MIN,
           SAMPLING_JITTER_MAX, OUTAGE_SHARE_MAX, OUTAGE_DURATION_MIN, SPLIT_BLOCK);
}

/* First test rank in a group: ranks go training, validation, test (valid: validation is the test part, test ranks dropped). */
static uint32_t split_test_rank(bool valid)
{
    return SPLIT_GROUP - SPLIT_TEST - (valid ? SPLIT_VALID : 0u);
}

/* Split into SPLIT_BLOCK blocks, rank each within its group (random permutation, SPLIT_SEED), and concatenate kept blocks by rank then recording order (training part [0, *n_train) first).
 * Times continue one period across junctions; recorded times go to t_rec.
 * False out of memory or if a part is empty. */
static bool trace_split(trace_t *tr, bool valid, uint32_t *n_train)
{
    /* --- Count the blocks, allocate --- */
    const double period = trace_period(tr);
    const uint32_t nb = (uint32_t)floor((tr->t[tr->n - 1u] + period) / SPLIT_BLOCK + (double)TIME_EPS);
    if (nb == 0u) {
        fprintf(stderr, "trace shorter than one block (SPLIT_BLOCK = %g s)\n", SPLIT_BLOCK);
        return false;
    }
    uint32_t *bounds = malloc((nb + 1u) * sizeof(*bounds));
    uint8_t  *rank   = malloc(nb * sizeof(*rank));
    double   *t      = malloc(tr->n * sizeof(*t));
    double   *t_rec  = malloc(tr->n * sizeof(*t_rec));
    float    *p      = malloc(tr->n * sizeof(*p));
    uint32_t *first  = malloc(tr->n * sizeof(*first));
    if (bounds == NULL || rank == NULL || t == NULL || t_rec == NULL || p == NULL || first == NULL) {
        fprintf(stderr, "out of memory\n");
        free(bounds); free(rank); free(t); free(t_rec); free(p); free(first);
        return false;
    }

    /* --- First sample of every block (bounds[nb]: trace end) --- */
    uint32_t i = 0u;
    for (uint32_t b = 0u; b < nb; b++) {
        while (i < tr->n && tr->t[i] < (double)b * SPLIT_BLOCK) {
            i++;
        }
        bounds[b] = i;
    }
    bounds[nb] = tr->n;

    /* --- Ranks of each group: a random permutation --- */
    uint32_t state = SPLIT_SEED;
    for (uint32_t g = 0u; g < nb; g += SPLIT_GROUP) {
        uint8_t perm[SPLIT_GROUP];
        for (uint32_t k = 0u; k < SPLIT_GROUP; k++) {
            perm[k] = (uint8_t)k;
        }
        for (uint32_t k = SPLIT_GROUP - 1u; k > 0u; k--) {   /* Fisher-Yates */
            uint32_t j = viscum_rng_next(&state) % (k + 1u);
            uint8_t tmp = perm[k];
            perm[k] = perm[j];
            perm[j] = tmp;
        }
        for (uint32_t k = 0u; k < SPLIT_GROUP && g + k < nb; k++) {
            rank[g + k] = perm[k];
        }
    }

    /* --- Concatenate kept blocks by rank then recording order (empty ones: recording gaps, skipped) --- */
    const uint32_t r_test = split_test_rank(valid);
    const uint32_t r_end  = valid ? SPLIT_GROUP - SPLIT_TEST : SPLIT_GROUP;
    uint32_t n = 0u;
    double t_next = 0.0;
    *n_train = 0u;
    uint32_t n_blocks_train = 0u, n_blocks_test = 0u;
    for (uint32_t r = 0u; r < r_end; r++) {
        if (r == r_test) {
            *n_train = n;
        }
        for (uint32_t b = 0u; b < nb; b++) {
            const uint32_t s = bounds[b];
            if (rank[b] != r || bounds[b + 1u] == s) {
                continue;
            }
            for (uint32_t j = s; j < bounds[b + 1u]; j++, n++) {
                t[n]     = t_next + (tr->t[j] - tr->t[s]);
                t_rec[n] = tr->t[j];
                p[n]     = tr->p[j];
                first[n] = n - (j - s);
            }
            t_next = t[n - 1u] + period;
            if (r < r_test) {
                n_blocks_train++;
            } else {
                n_blocks_test++;
            }
        }
    }

    /* --- Install the new samples --- */
    free(bounds);
    free(rank);
    free(tr->t);
    free(tr->p);
    tr->t     = t;
    tr->p     = p;
    tr->t_rec = t_rec;
    tr->first = first;
    tr->n     = n;
    if (n_blocks_train == 0u || n_blocks_test == 0u) {
        fprintf(stderr, "%u blocks of %g s: too few for every part (SPLIT_GROUP %u)\n", nb, SPLIT_BLOCK, SPLIT_GROUP);
        return false;
    }
    return true;
}

/* Set tr->off for samples [first, n): one read in step from each block start, others TRACE_SKIPPED; outages of read samples follow a two-state Markov chain (fail, recover; OUTAGE_SEED), restarted working per block.
 * *n_off: read samples lost.
 * tr->off stays NULL if nothing is perturbed.
 * False out of memory or if outages never end. */
static bool trace_sensor(trace_t *tr, uint32_t first, uint32_t step, double fail, double recover, uint32_t *n_off)
{
    *n_off = 0u;
    free(tr->off);
    tr->off = NULL;
    tr->read_step = step;
    if ((fail == 0.0 && step == 1u) || first >= tr->n) {
        return true;
    }
    if (fail > 0.0 && recover <= 0.0) {
        fprintf(stderr, "sensor outages that never end\n");
        return false;
    }
    tr->off = calloc(tr->n, sizeof(*tr->off));
    if (tr->off == NULL) {
        fprintf(stderr, "out of memory\n");
        return false;
    }

    /* --- Mark skipped samples; one chain transition per read sample --- */
    uint32_t state = OUTAGE_SEED;
    bool working = true;
    for (uint32_t i = first; i < tr->n; i++) {
        const uint32_t f = trace_block_first(tr, i);
        if ((i - f) % step != 0u) {
            tr->off[i] = TRACE_SKIPPED;
            continue;
        }
        if (f == i) {
            working = true;
        } else if (fail > 0.0) {
            double u = (double)viscum_rng_uniform(&state);
            working = working ? (u >= fail) : (u < recover);
        }
        tr->off[i] = working ? TRACE_READ : TRACE_LOST;
        *n_off += working ? 0u : 1u;
    }
    return true;
}

/* Next jittered interval: period * (1 + jitter * sqrt(3) * (2u - 1)), u uniform, i.e. relative std jitter. */
static double sampling_step(double period, double jitter, uint32_t *state)
{
    return period * (1.0 + jitter * sqrt(3.0) * (2.0 * (double)viscum_rng_uniform(state) - 1.0));
}

/* Resample the test part [*first, n) on a jittered clock (JITTER_SEED), interpolating linearly within each block; the training part is copied unchanged (period_nominal keeps its period).
 * Recorded samples stay in t_clean/p_clean as ground truth; *first is updated.
 * No-op without jitter.
 * False out of memory. */
static bool perturbed_sampling(trace_t *tr, uint32_t *first, double jitter)
{
    if (jitter == 0.0) {
        return true;  /* no-op */
    }
    const double period = trace_period(tr);

    /* --- Count the new samples (same draws as the fill below) --- */
    uint32_t n = 0u, n_first = 0u;
    uint32_t state = JITTER_SEED;
    for (uint32_t b = 0u; b < tr->n; b = trace_block_end(tr, b)) {
        if (b == *first) {
            n_first = n;
        }
        const uint32_t e = trace_block_end(tr, b);
        if (b < *first) {
            n += e - b;
            continue;
        }
        const double t_end = tr->t[e - 1u];
        for (double t = tr->t[b]; t <= t_end + (double)TIME_EPS; n++) {
            t += sampling_step(period, jitter, &state);
        }
    }
    if (*first >= tr->n) {
        n_first = n;
    }

    /* --- Allocate the new trace --- */
    double   *t     = malloc(n * sizeof(*t));
    double   *t_rec = malloc(n * sizeof(*t_rec));
    float    *p     = malloc(n * sizeof(*p));
    uint32_t *fst   = malloc(n * sizeof(*fst));
    uint32_t *at    = malloc(n * sizeof(*at));
    if (t == NULL || t_rec == NULL || p == NULL || fst == NULL || at == NULL) {
        fprintf(stderr, "out of memory\n");
        free(t); free(t_rec); free(p); free(fst); free(at);
        return false;
    }

    /* --- Copy training blocks, interpolate test blocks at the new instants --- */
    uint32_t i = 0u;
    state = JITTER_SEED;
    for (uint32_t b = 0u; b < tr->n; b = trace_block_end(tr, b)) {
        const uint32_t e = trace_block_end(tr, b);
        if (b < *first) {
            for (uint32_t k = b; k < e; k++, i++) {
                t[i]     = tr->t[k];
                t_rec[i] = trace_time_recorded(tr, k);
                p[i]     = tr->p[k];
                fst[i]   = i - (k - b);
                at[i]    = k;
            }
            continue;
        }
        const double t_end = tr->t[e - 1u];
        uint32_t k = b;
        for (double tk = tr->t[b]; tk <= t_end + (double)TIME_EPS; i++) {
            while (k + 1u < e && tr->t[k + 1u] <= tk) {
                k++;
            }
            double u = 0.0;
            if (k + 1u < e) {
                double dt = tr->t[k + 1u] - tr->t[k];
                u = (dt > 0.0) ? (tk - tr->t[k]) / dt : 0.0;
            }
            t[i]     = tk;
            t_rec[i] = trace_time_recorded(tr, k) + (tk - tr->t[k]);
            p[i]     = (u == 0.0) ? tr->p[k] : (float)((double)tr->p[k] + u * ((double)tr->p[k + 1u] - (double)tr->p[k]));
            fst[i]   = (tk == tr->t[b]) ? i : fst[i - 1u];
            at[i]    = k;
            tk += sampling_step(period, jitter, &state);
        }
    }

    /* --- Recorded trace becomes the ground truth; install the new one --- */
    tr->period_nominal = period;
    tr->t_clean     = tr->t;
    tr->p_clean     = tr->p;
    tr->first_clean = tr->first;
    tr->n_clean     = tr->n;
    free(tr->t_rec);
    tr->t        = t;
    tr->t_rec    = t_rec;
    tr->p        = p;
    tr->first    = fst;
    tr->clean_at = at;
    tr->n        = n;
    *first       = n_first;
    return true;
}

/* Outage chain probabilities per read (test_period apart):
 * recover = test_period / duration, fail = recover * share / (1 - share); fail 0 without outages.
 * False if the duration is missing or too short. */
static bool outage_chain(const trace_input_t *in, double test_period, double *fail, double *recover)
{
    *fail = 0.0;
    *recover = 1.0;
    if (in->outage_share == 0.0) {
        return true;
    }
    if (isnan(in->outage_duration)) {
        fprintf(stderr, "--outage-share needs --outage-duration\n");
        return false;
    }
    *recover = fmin(test_period / in->outage_duration, 1.0);
    *fail = *recover * in->outage_share / (1.0 - in->outage_share);
    if (*fail > 1.0) {
        fprintf(stderr, "outages of %g s too short to lose %g of the samples at %g s per sample\n", in->outage_duration, in->outage_share, test_period);
        return false;
    }
    return true;
}

bool trace_input_load(const trace_input_t *in, bool valid, trace_t *tr, uint32_t *n_train, uint32_t *n_off)
{
    /* --- Load, resample, split into blocks --- */
    if (!trace_load(tr, in->file, in->scale, WARMUP_TIME)) {
        return false;
    }
    if (!trace_resample(tr, in->resample) || !trace_split(tr, valid, n_train)) {
        trace_free(tr);
        return false;
    }

    /* --- 1 / sample_rate must be an integer --- */
    const double steps = 1.0 / in->sample_rate;
    const uint32_t step = (uint32_t)lround(steps);
    if (fabs(steps - (double)step) > SAMPLING_RATE_TOL * steps) {
        fprintf(stderr, "--sample-rate=%g: one sample in 1 / F read, a whole number (1, 0.5, 0.2, 0.1, ...)\n", in->sample_rate);
        trace_free(tr);
        return false;
    }

    /* --- Perturb the test part: jitter, sensor rate, outages --- */
    const double period = trace_period(tr);
    double fail, recover;
    if (!perturbed_sampling(tr, n_train, in->jitter) ||
        !outage_chain(in, period * (double)step, &fail, &recover) ||
        !trace_sensor(tr, *n_train, step, fail, recover, n_off)) {
        trace_free(tr);
        return false;
    }
    return true;
}

uint32_t trace_block_first(const trace_t *tr, uint32_t i)
{
    return (tr->first != NULL) ? tr->first[i] : 0u;
}

/* Time since the start of the block of sample i (s). */
static double trace_block_elapsed(const trace_t *tr, uint32_t i)
{
    return tr->t[i] - tr->t[trace_block_first(tr, i)];
}

bool trace_block_warm(const trace_t *tr, uint32_t i)
{
    return trace_block_elapsed(tr, i) >= SPLIT_WARMUP;
}

uint32_t trace_block_end(const trace_t *tr, uint32_t i)
{
    const uint32_t f = trace_block_first(tr, i);
    uint32_t j = i + 1u;
    while (j < tr->n && trace_block_first(tr, j) == f) {
        j++;
    }
    return j;
}

uint32_t trace_reads(const trace_t *tr, uint32_t first)
{
    uint32_t n = 0u;
    for (uint32_t i = first; i < tr->n; i++) {
        n += (tr->off != NULL && tr->off[i] == TRACE_SKIPPED) ? 0u : 1u;
    }
    return n;
}

double trace_time_recorded(const trace_t *tr, uint32_t i)
{
    return (tr->t_rec != NULL) ? tr->t_rec[i] : tr->t[i];
}

bool trace_observe(const trace_t *tr, uint32_t i, float *t, float *p)
{
    if (!trace_read(tr, i, t, p)) {
        return false;
    }
    if (tr->off != NULL && tr->off[i] != TRACE_READ) {
        *p = NAN;   /* lost or not read */
    }
    return true;
}

void trace_free(trace_t *tr)
{
    free(tr->t);
    free(tr->p);
    free(tr->off);
    free(tr->first);
    free(tr->t_rec);
    free(tr->t_clean);
    free(tr->p_clean);
    free(tr->first_clean);
    free(tr->clean_at);
    (void)memset(tr, 0, sizeof(*tr));
}

bool trace_read(const trace_t *tr, uint32_t i, float *t, float *p)
{
    if (i >= tr->n) {
        return false;
    }
    *t = (float)tr->t[i];
    *p = tr->p[i];
    return true;
}

double trace_period(const trace_t *tr)
{
    if (tr->period_nominal > 0.0) {
        return tr->period_nominal;  /* resampled: the training period */
    }
    return tr->t[tr->n - 1u] / (double)(tr->n - 1u);  /* times start at 0 */
}

double trace_mean(const trace_t *tr, uint32_t n)
{
    double mean = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        mean += (double)tr->p[i];
    }
    return mean / (double)n;
}

void trace_range(const trace_t *tr, uint32_t n, float *lo, float *hi)
{
    *lo = tr->p[0];
    *hi = tr->p[0];
    for (uint32_t i = 1u; i < n; i++) {
        *lo = fminf(*lo, tr->p[i]);
        *hi = fmaxf(*hi, tr->p[i]);
    }
}

bool trace_truth(const trace_t *tr, uint32_t i, float horizon, float *p_true, float *acc_true)
{
    /* --- Truth from the clean trace, interval [k, k + 1] holding t[i] --- */
    const double  t0 = tr->t[i];
    const double  t_end = t0 + (double)horizon;
    const double *t = tr->t;
    const float  *p = tr->p;
    const uint32_t *first = tr->first;
    uint32_t n = tr->n, k = i;
    if (tr->t_clean != NULL) {
        t = tr->t_clean;
        p = tr->p_clean;
        first = tr->first_clean;
        n = tr->n_clean;
        k = tr->clean_at[i];
    }
    const uint32_t f = (first != NULL) ? first[k] : 0u;
#define SAME_BLOCK(j) ((first != NULL) ? first[j] == f : true)

    /* --- Value at t0 --- */
    double t_cur = t[k], p_cur = (double)p[k];
    if (t0 != t[k] && k + 1u < n && SAME_BLOCK(k + 1u)) {
        double dt = t[k + 1u] - t[k];
        p_cur = (double)p[k] + ((dt > 0.0) ? (t0 - t[k]) / dt : 0.0) * ((double)p[k + 1u] - (double)p[k]);
        t_cur = t0;
    }

    /* --- Full intervals before the horizon (trapezoids) --- */
    double acc = 0.0;
    while (k + 1u < n && SAME_BLOCK(k + 1u) && t[k + 1u] <= t_end) {
        acc += 0.5 * (p_cur + (double)p[k + 1u]) * (t[k + 1u] - t_cur);
        k++;
        t_cur = t[k];
        p_cur = (double)p[k];
    }
    if (k + 1u >= n || !SAME_BLOCK(k + 1u)) {
        return false;
    }
#undef SAME_BLOCK

    /* --- Value at the horizon, partial last interval --- */
    double dt = t[k + 1u] - t[k];
    double u  = (dt > 0.0) ? (t_end - t[k]) / dt : 0.0;
    double p_end = (double)p[k] + u * ((double)p[k + 1u] - (double)p[k]);
    acc += 0.5 * (p_cur + p_end) * (t_end - t_cur);

    *p_true   = (float)p_end;
    *acc_true = (float)acc;
    return true;
}
