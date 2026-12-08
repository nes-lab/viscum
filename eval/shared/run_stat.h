/* ============================================================
 * run_stat.h - Mean and standard deviation over the runs (host and device)
 *
 * One value per run (DEFAULT_RUNS runs, run k seeded RUN_SEED(k)).
 * Welford's algorithm: no cancellation, identical values give a deviation of exactly 0.
 * ============================================================ */

#ifndef RUN_STAT_H
#define RUN_STAT_H

#include <stdint.h>
#include <math.h>

typedef struct {
    double   mean;
    double   m2;                            /* sum of the squared gaps to the mean */
    uint32_t n;                             /* runs with a value (NAN skipped) */
} run_stat_t;

/* Add the value of one run to s; skip NAN. */
static inline void run_stat_add(run_stat_t *s, double x)
{
    if (isnan(x)) {
        return;
    }
    s->n++;
    double d = x - s->mean;
    s->mean += d / (double)s->n;
    s->m2 += d * (x - s->mean);
}

/* Return the mean of s, NAN without any value. */
static inline double run_stat_mean(const run_stat_t *s)
{
    return (s->n > 0u) ? s->mean : (double)NAN;
}

/* Return the sample standard deviation of s, 0 with one value, NAN without any. */
static inline double run_stat_std(const run_stat_t *s)
{
    if (s->n < 2u) {
        return (s->n == 1u) ? 0.0 : (double)NAN;
    }
    return sqrt(s->m2 / (double)(s->n - 1u));
}

#endif /* RUN_STAT_H */
