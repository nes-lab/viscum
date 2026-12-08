/* ============================================================
 * viscum_training.c - Model training (offline only, see .h)
 * ============================================================ */

#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "viscum_training.h"

/* ---------------- Clustering ---------------- */

/* Nearest 8-bit level of x on the grid lo + q * step (step 0: 0). */
static uint8_t quantise(float x, float lo, float step)
{
    float q = (step > 0.0f) ? roundf((x - lo) / step) : 0.0f;
    return (uint8_t)fminf(fmaxf(q, 0.0f), (float)VISCUM_QUANT_MAX);
}

/* Quantise the picked motifs[pick[n_ex]] into exemplars (durations on (0, max], relative shapes on [min, max], weights scaled to [1, VISCUM_QUANT_MAX]), store their decoded areas and sum the weights per regime (regime exemplar ranges must be set first). */
static void store_exemplars(viscum_regime_set_t *rs, const viscum_motif_t *motifs, const uint32_t *pick, const uint32_t *weight, uint32_t n_ex)
{
    /* --- Scale the weights to at most VISCUM_QUANT_MAX --- */
    uint32_t w_max = 0u;
    for (uint32_t e = 0u; e < n_ex; e++) {
        w_max = (weight[e] > w_max) ? weight[e] : w_max;
    }
    float w_scale = (w_max > VISCUM_QUANT_MAX) ? (float)VISCUM_QUANT_MAX / (float)w_max : 1.0f;

    /* --- Quantisation steps from the ranges of the picked motifs --- */
    float dur_max = 0.0f, lo = INFINITY, hi = -INFINITY;
    for (uint32_t e = 0u; e < n_ex; e++) {
        const viscum_motif_t *m = &motifs[pick[e]];
        dur_max = fmaxf(dur_max, m->duration);
        for (uint32_t k = 0u; k < VISCUM_MOTIF_POINTS; k++) {
            lo = fminf(lo, m->shape[k] - m->shape[0]);
            hi = fmaxf(hi, m->shape[k] - m->shape[0]);
        }
    }
    rs->dur_step   = dur_max / (float)VISCUM_QUANT_MAX;
    rs->shape_lo   = lo;
    rs->shape_step = (hi - lo) / (float)VISCUM_QUANT_MAX;

    /* --- Quantise the exemplars, store the area of each decoded one --- */
    for (uint32_t e = 0u; e < n_ex; e++) {
        const viscum_motif_t *m = &motifs[pick[e]];
        viscum_exemplar_t *ex = &rs->exemplars[e];
        uint8_t d = quantise(m->duration, 0.0f, rs->dur_step);
        ex->duration = (d > 0u) ? d : 1u;
        uint8_t w = quantise((float)weight[e] * w_scale, 0.0f, 1.0f);
        ex->weight = (w > 0u) ? w : 1u;
        for (uint32_t k = 0u; k < VISCUM_MOTIF_POINTS; k++) {
            ex->shape[k] = quantise(m->shape[k] - m->shape[0], rs->shape_lo, rs->shape_step);
        }
        viscum_motif_t decoded;
        float cum[VISCUM_MOTIF_POINTS];
        viscum_regime_exemplar(rs, e, &decoded);
        viscum_motif_cumulate(&decoded, cum);
        rs->areas[e] = cum[VISCUM_MOTIF_POINTS - 1u];
    }
    rs->n_exemplars = n_ex;

    /* --- Sum the exemplar weights of every regime --- */
    for (uint32_t c = 0u; c < rs->n_regimes; c++) {
        viscum_regime_t *r = &rs->regimes[c];
        r->ex_weight = 0u;
        for (uint32_t j = r->ex_first; j < (uint32_t)r->ex_first + r->ex_count; j++) {
            r->ex_weight = (uint16_t)(r->ex_weight + rs->exemplars[j].weight);
        }
    }
}

/* Euclidean distance of two feature vectors. */
static float feat_dist(const float *a, const float *b)
{
    return sqrtf(viscum_regime_dist2(a, b));
}

/* Assign every member to its nearest exemplar, count them in size[n_ex]. */
static void medoids_assign(const float *feat, const uint32_t *members, uint32_t m, const uint32_t *pick, uint32_t n_ex, uint32_t *assign, uint32_t *size)
{
    (void)memset(size, 0, n_ex * sizeof(size[0]));
    for (uint32_t i = 0u; i < m; i++) {
        const float *f = &feat[members[i] * VISCUM_FEAT_DIM];
        float best = INFINITY;
        for (uint32_t e = 0u; e < n_ex; e++) {
            float d = feat_dist(f, &feat[pick[e] * VISCUM_FEAT_DIM]);
            if (d < best) {
                best = d;
                assign[i] = e;
            }
        }
        size[assign[i]]++;
    }
}

/* K-medoids on one regime: assign members to the nearest exemplar, move each exemplar to its cluster's medoid, until none moves.
 * pick[n_ex]: exemplar motif indices (in/out); weight[n_ex]: cluster sizes (0 = empty); members[m]: the regime's motifs; work[2 m]. */
static void refine_medoids(const float *feat, const uint32_t *members, uint32_t m, uint32_t *pick, uint32_t *weight, uint32_t n_ex, uint32_t *work)
{
    uint32_t *assign = work;                /* cluster of every member */
    uint32_t *by_cl  = work + m;            /* members grouped by cluster */
    uint32_t first[VISCUM_MAX_EXEMPLARS + 1u];
    for (uint32_t it = 0u; it < VISCUM_KMEDOIDS_ITERS; it++) {
        /* --- Assign the members, count them in weight --- */
        medoids_assign(feat, members, m, pick, n_ex, assign, weight);

        /* --- Group the members by cluster (counting sort) --- */
        first[0] = 0u;
        for (uint32_t e = 0u; e < n_ex; e++) {
            first[e + 1u] = first[e] + weight[e];
        }
        for (uint32_t e = 0u; e < n_ex; e++) {
            weight[e] = first[e];           /* fill position */
        }
        for (uint32_t i = 0u; i < m; i++) {
            by_cl[weight[assign[i]]++] = i;
        }

        /* --- Find the medoid of every cluster --- */
        bool moved = false;
        for (uint32_t e = 0u; e < n_ex; e++) {
            double best = INFINITY;
            uint32_t medoid = pick[e];
            for (uint32_t a = first[e]; a < first[e + 1u]; a++) {
                const float *fa = &feat[members[by_cl[a]] * VISCUM_FEAT_DIM];
                double cost = 0.0;
                for (uint32_t b = first[e]; b < first[e + 1u] && cost < best; b++) {   /* stop once the cost exceeds the best */
                    cost += (double)feat_dist(fa, &feat[members[by_cl[b]] * VISCUM_FEAT_DIM]);
                }
                if (cost < best) {
                    best = cost;
                    medoid = members[by_cl[a]];
                }
            }
            moved = moved || (medoid != pick[e]);
            pick[e] = medoid;
        }
        if (!moved) {
            break;
        }
    }

    /* --- Assign the members to the final medoids, count them in weight --- */
    medoids_assign(feat, members, m, pick, n_ex, assign, weight);
}

/* Feature normalisation: mean and inverse deviation of the durations and (pooled) of the relative shape values. */
static void compute_scales(viscum_regime_set_t *rs, const viscum_motif_t *motifs, uint32_t n, float w_dur)
{
    /* Sums and sums of squares (durations: sd, sd2; shape: ss, ss2) */
    double sd = 0.0, sd2 = 0.0, ss = 0.0, ss2 = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        sd  += (double)motifs[i].duration;
        sd2 += (double)motifs[i].duration * (double)motifs[i].duration;
        for (uint32_t k = 0u; k < VISCUM_MOTIF_POINTS; k++) {
            double x = (double)motifs[i].shape[k] - (double)motifs[i].shape[0];
            ss  += x;
            ss2 += x * x;
        }
    }

    /* Variances: E[x^2] - E[x]^2 */
    double n_s = (double)n * VISCUM_MOTIF_POINTS;
    double var_d = sd2 / n - (sd / n) * (sd / n);
    double var_s = ss2 / n_s - (ss / n_s) * (ss / n_s);

    /* Inverse deviations: 1 for a zero variance */
    rs->mean_dur      = (float)(sd / n);
    rs->inv_std_dur   = (var_d > 0.0) ? (float)(1.0 / sqrt(var_d)) : 1.0f;
    rs->mean_shape    = (float)(ss / n_s);
    rs->inv_std_shape = (var_s > 0.0) ? (float)(1.0 / sqrt(var_s)) : 1.0f;
    rs->w_dur         = w_dur;
}

/* Assign every point to its nearest centroid; true if a label changed. */
static bool kmeans_assign(const float *feat, uint32_t n, const float *centers, uint32_t k, uint8_t *assignment)
{
    bool changed = false;
    for (uint32_t i = 0u; i < n; i++) {
        float best_d = INFINITY;
        uint8_t best_c = 0u;
        for (uint32_t c = 0u; c < k; c++) {
            float d = viscum_regime_dist2(&feat[i * VISCUM_FEAT_DIM], &centers[c * VISCUM_FEAT_DIM]);
            if (d < best_d) {
                best_d = d;
                best_c = (uint8_t)c;
            }
        }
        changed = changed || (assignment[i] != best_c);
        assignment[i] = best_c;
    }
    return changed;
}

/* K-means init order: duration feature, nudged by the relative end value so that equal durations rarely tie (qsort comparator, hence a global). */
static const float *init_feat;

static int cmp_init(const void *pa, const void *pb)
{
    const float *a = &init_feat[*(const uint32_t *)pa * VISCUM_FEAT_DIM];
    const float *b = &init_feat[*(const uint32_t *)pb * VISCUM_FEAT_DIM];
    float ka = a[0] + VISCUM_KMEANS_INIT_NUDGE * a[VISCUM_FEAT_DIM - 1u];
    float kb = b[0] + VISCUM_KMEANS_INIT_NUDGE * b[VISCUM_FEAT_DIM - 1u];
    return (ka > kb) - (ka < kb);
}

/* Lloyd k-means.
 * centers[k * VISCUM_FEAT_DIM], assignment[n] in [0, k). */
static void kmeans(const float *feat, uint32_t n, uint32_t k, uint32_t *order, float *centers, uint8_t *assignment)
{
    /* --- Init: points evenly spread along the init order --- */
    for (uint32_t i = 0u; i < n; i++) {
        order[i] = i;
    }
    init_feat = feat;
    qsort(order, n, sizeof(order[0]), cmp_init);
    for (uint32_t c = 0u; c < k; c++) {
        (void)memcpy(&centers[c * VISCUM_FEAT_DIM], &feat[order[((uint64_t)c * n) / k] * VISCUM_FEAT_DIM], VISCUM_FEAT_DIM * sizeof(float));
    }

    /* --- Iterate: assign, stop when stable, update the centroids --- */
    for (uint32_t it = 0u; it < VISCUM_KMEANS_ITERS; it++) {
        bool changed = kmeans_assign(feat, n, centers, k, assignment);
        if (!changed && it > 0u) {
            break;
        }

        /* Centroid = mean of its points (kept if empty) */
        double sum[VISCUM_MAX_REGIMES][VISCUM_FEAT_DIM];
        uint32_t cnt[VISCUM_MAX_REGIMES] = {0};
        (void)memset(sum, 0, sizeof(sum));
        for (uint32_t i = 0u; i < n; i++) {
            for (uint32_t d = 0u; d < VISCUM_FEAT_DIM; d++) {
                sum[assignment[i]][d] += (double)feat[i * VISCUM_FEAT_DIM + d];
            }
            cnt[assignment[i]]++;
        }
        for (uint32_t c = 0u; c < k; c++) {
            for (uint32_t d = 0u; cnt[c] > 0u && d < VISCUM_FEAT_DIM; d++) {
                centers[c * VISCUM_FEAT_DIM + d] = (float)(sum[c][d] / cnt[c]);
            }
        }
    }
    (void)kmeans_assign(feat, n, centers, k, assignment);  /* final centroids (matters at the iteration limit) */
}

uint32_t viscum_train_regimes(viscum_regime_set_t *rs, const viscum_motif_t *motifs,
                              uint32_t n, uint32_t n_regimes, uint32_t n_exemplars,
                              float w_dur, bool medoids, uint8_t *labels, float *feat,
                              uint32_t *order, uint32_t *work)
{
    /* --- Check the arguments --- */
    if (rs == NULL || motifs == NULL || n == 0u || n_regimes == 0u || n_exemplars == 0u ||
        labels == NULL || feat == NULL || order == NULL || (medoids && work == NULL)) {
        return 0u;
    }

    /* --- k clusters, VISCUM_MAX_EXEMPLARS shared among them --- */
    uint32_t k = (n_regimes < n) ? n_regimes : n;
    if (k > VISCUM_MAX_REGIMES) {
        k = VISCUM_MAX_REGIMES;
    }
    uint32_t per_regime = VISCUM_MAX_EXEMPLARS / k;
    if (n_exemplars < per_regime) {
        per_regime = n_exemplars;
    }

    /* --- Extract features and apply k-means --- */
    (void)memset(rs, 0, sizeof(*rs));
    compute_scales(rs, motifs, n, w_dur);
    for (uint32_t i = 0u; i < n; i++) {
        viscum_regime_features(rs, &motifs[i], &feat[i * VISCUM_FEAT_DIM]);
    }
    float centers[VISCUM_MAX_REGIMES * VISCUM_FEAT_DIM];
    kmeans(feat, n, k, order, centers, labels);     /* labels[i]: cluster in [0, k) for now */

    /* --- Learn regimes --- */
    uint8_t relabel[VISCUM_MAX_REGIMES];
    uint32_t pick[VISCUM_MAX_EXEMPLARS];    /* motif indices of the exemplars */
    uint32_t weight[VISCUM_MAX_EXEMPLARS];  /* members they stand for */
    uint32_t n_pick = 0u;
    uint32_t fitted = 0u;

    for (uint32_t c = 0u; c < k; c++) {
        /* Members of cluster c in order[0, members) */
        uint32_t members = 0u;
        for (uint32_t i = 0u; i < n; i++) {
            if (labels[i] == c) {
                order[members++] = i;
            }
        }

        relabel[c] = 0u;
        if (members == 0u) {
            continue;
        }

        /* Regime number fitted (label fitted + 1) */
        viscum_regime_t *r = &rs->regimes[fitted];
        uint32_t n_ex = (members < per_regime) ? members : per_regime;
        r->ex_first = (uint16_t)n_pick;
        (void)memcpy(r->centroid, &centers[c * VISCUM_FEAT_DIM], sizeof(r->centroid));

        /* Mean value: integral of its members over their total duration */
        double integral = 0.0, duration = 0.0;
        for (uint32_t i = 0u; i < members; i++) {
            const viscum_motif_t *m = &motifs[order[i]];
            float cum[VISCUM_MOTIF_POINTS];
            viscum_motif_cumulate(m, cum);
            integral += (double)cum[VISCUM_MOTIF_POINTS - 1u];
            duration += (double)m->duration;
        }
        r->mean = (duration > 0.0) ? (float)(integral / duration) : motifs[order[0]].shape[0];

        /* Exemplars evenly spread among the members, first to last */
        uint32_t *p = &pick[n_pick];
        uint32_t *w = &weight[n_pick];
        for (uint32_t e = 0u; e < n_ex; e++) {
            uint32_t i = (n_ex > 1u) ? (uint32_t)(((uint64_t)e * (members - 1u)) / (n_ex - 1u)) : 0u;
            p[e] = order[i];
            w[e] = 1u;
        }

        /* Optional k-medoids (an exemplar left empty gets weight 0) */
        if (medoids) {
            refine_medoids(feat, order, members, p, w, n_ex, work);
        }

        /* Drop the exemplars of weight 0 */
        uint32_t kept = 0u;
        for (uint32_t e = 0u; e < n_ex; e++) {
            if (w[e] > 0u) {
                p[kept] = p[e];
                w[kept] = w[e];
                kept++;
            }
        }

        r->ex_count = (uint16_t)kept;
        n_pick += kept;
        relabel[c] = (uint8_t)(fitted + 1u);  /* 0 is the null label */
        fitted++;
    }

    /* --- Quantise the exemplars into the regime set --- */
    rs->n_regimes = fitted;
    store_exemplars(rs, motifs, pick, weight, n_pick);

    /* --- Cluster indices to regime labels (1..fitted) --- */
    for (uint32_t i = 0u; i < n; i++) {
        labels[i] = relabel[labels[i]];
    }

    return fitted;
}

/* ---------------- N-grams ---------------- */

/* N-gram selection order: empty slots last, then increasing order, decreasing count, history (deterministic). */
static int cmp_ngram(const void *pa, const void *pb)
{
    const viscum_ngram_t *a = (const viscum_ngram_t *)pa;
    const viscum_ngram_t *b = (const viscum_ngram_t *)pb;
    if ((a->hist_len == 0u) != (b->hist_len == 0u)) {
        return (a->hist_len == 0u) ? 1 : -1;
    }
    if (a->hist_len != b->hist_len) {
        return (a->hist_len < b->hist_len) ? -1 : 1;
    }
    uint32_t ta = viscum_ngram_total(a);
    uint32_t tb = viscum_ngram_total(b);
    if (ta != tb) {
        return (ta > tb) ? -1 : 1;
    }
    return memcmp(a->hist, b->hist, a->hist_len);
}

uint32_t viscum_train_ngrams(viscum_predictor_t *pred, const uint8_t *labels, uint32_t n, viscum_ngram_t *work, uint32_t n_work)
{
    /* --- Counting table on the work storage --- */
    viscum_ngram_table_t counts;
    if (pred == NULL || labels == NULL || !viscum_ngram_init(&counts, work, n_work)) {
        return 0u;
    }

    /* --- Count every n-gram ending on each label, and the labels --- */
    uint8_t hist[VISCUM_NGRAM_MAX_ORDER];
    uint8_t hist_len = 0u;
    (void)memset(pred->unigram, 0, sizeof(pred->unigram));
    for (uint32_t i = 0u; i < n; i++) {
        uint8_t label = labels[i];
        if (label == 0u || label > VISCUM_MAX_REGIMES) {
            hist_len = 0u;  /* the null label breaks the history */
            continue;
        }
        pred->unigram[label - 1u]++;

        /* Count the label after each suffix of the history */
        for (uint8_t order = 1u; order <= hist_len; order++) {
            viscum_ngram_t *e = viscum_ngram_register(&counts, &hist[hist_len - order], order);
            if (e != NULL && e->obs_cnts[label - 1u] < UINT16_MAX) {
                e->obs_cnts[label - 1u]++;
            }
        }
        viscum_hist_push(hist, &hist_len, pred->cfg.hist_order, label);
    }

    /* --- Keep the usable n-grams in the predictor table --- */
    uint32_t n_seen = counts.used;
    qsort(work, n_work, sizeof(*work), cmp_ngram);       /* no longer a hash table after this */
    uint32_t budget = (uint32_t)(VISCUM_NGRAM_MAX_LOAD * (float)pred->ngrams.cap);
    for (uint32_t k = 0u; k < n_seen && pred->ngrams.used < budget; k++) {
        if (!viscum_ngram_usable(&work[k], pred->cfg.ngram_min_obs)) {
            continue;
        }
        viscum_ngram_t *e = viscum_ngram_register(&pred->ngrams, work[k].hist, work[k].hist_len);
        if (e != NULL) {
            (void)memcpy(e->obs_cnts, work[k].obs_cnts, sizeof(e->obs_cnts));
        }
    }
    return n_seen;
}

/* qsort comparator of compact keys. */
static int cmp_u16(const void *pa, const void *pb)
{
    uint16_t a = *(const uint16_t *)pa;
    uint16_t b = *(const uint16_t *)pb;
    return (a > b) - (a < b);
}

bool viscum_train_compact_ngrams(viscum_predictor_t *pred, uint32_t n_regimes, void *storage, uint32_t n_bytes)
{
    /* --- Labels and histories must fit the 16-bit keys --- */
    if (pred == NULL || storage == NULL || n_regimes == 0u || n_regimes > VISCUM_NGRAM_COMPACT_MAX_LABEL || pred->cfg.hist_order > VISCUM_NGRAM_COMPACT_MAX_ORDER) {
        return false;
    }
    const viscum_ngram_table_t *table = &pred->ngrams;

    /* --- Count the usable n-grams, check the storage --- */
    uint32_t n = 0u;
    for (uint32_t i = 0u; i < table->cap; i++) {
        n += viscum_ngram_usable(&table->entries[i], pred->cfg.ngram_min_obs) ? 1u : 0u;
    }
    if (n_bytes < n * ((uint32_t)sizeof(uint16_t) + n_regimes)) {
        return false;
    }

    /* --- Encode and sort the keys, attach the table --- */
    uint16_t *keys = (uint16_t *)storage;
    uint8_t  *cnts = (uint8_t *)(keys + n);
    uint32_t k = 0u;
    for (uint32_t i = 0u; i < table->cap; i++) {
        const viscum_ngram_t *e = &table->entries[i];
        if (viscum_ngram_usable(e, pred->cfg.ngram_min_obs)) {
            keys[k++] = viscum_ngram_key(e->hist, e->hist_len);
        }
    }
    qsort(keys, n, sizeof(keys[0]), cmp_u16);
    pred->compact.keys      = keys;
    pred->compact.cnts      = cnts;
    pred->compact.n         = n;
    pred->compact.n_regimes = n_regimes;

    /* --- Counts in the row of each key, rescaled to 8 bits --- */
    for (uint32_t i = 0u; i < table->cap; i++) {
        const viscum_ngram_t *e = &table->entries[i];
        if (!viscum_ngram_usable(e, pred->cfg.ngram_min_obs)) {
            continue;
        }
        uint8_t *row = &cnts[viscum_ngram_compact_lookup(&pred->compact, e->hist, e->hist_len) - cnts];

        /* One factor per row keeps the probabilities */
        uint16_t max = 0u;
        for (uint32_t c = 0u; c < n_regimes; c++) {
            max = (e->obs_cnts[c] > max) ? e->obs_cnts[c] : max;
        }
        float scale = (max > VISCUM_QUANT_MAX) ? (float)VISCUM_QUANT_MAX / (float)max : 1.0f;
        for (uint32_t c = 0u; c < n_regimes; c++) {
            uint16_t cnt = e->obs_cnts[c];
            float q = roundf((float)cnt * scale);
            row[c] = (cnt > 0u && q < 1.0f) ? 1u : (uint8_t)q;   /* an observed label stays possible */
        }
    }
    return true;
}

/* ---------------- Observation residual ---------------- */

bool viscum_train_residuals(viscum_predictor_t *pred, float *res, uint32_t n)
{
    if (pred == NULL || res == NULL || n == 0u) {
        return false;
    }

    /* --- Sort, then quantiles at equally spaced levels 0..1 --- */
    viscum_sort(res, n);

    viscum_resid_t *resid = &pred->resid;
    resid->n = VISCUM_RESID_POINTS;
    for (uint32_t k = 0u; k < resid->n; k++) {
        resid->q[k] = viscum_quantile(res, n, (float)k / (float)(resid->n - 1u));
    }

    return true;
}
