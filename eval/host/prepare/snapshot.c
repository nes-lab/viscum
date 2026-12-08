/* ============================================================
 * snapshot.c - Prediction snapshots (debug)
 * ============================================================ */

#include <stdio.h>
#include <string.h>
#include <math.h>

#include "config_prepare.h"
#include "snapshot.h"
#include "baselines_fit.h"
#include "report.h"
#include "export.h"
#include "metrics.h"

/* Capture everything needed to replay the prediction at sample i. */
static void snapshot_capture(snapshot_t *snap, const snapshot_store_t *store, const viscum_runtime_t *rt, const viscum_pred_ctx_t *ctx, uint32_t i, const float *scores, const float *vs)
{
    snap->i       = i;
    (void)memcpy(snap->scores, scores, sizeof(snap->scores));
    (void)memcpy(snap->vs, vs, sizeof(snap->vs));
    snap->ctx     = *ctx;
    snap->base_ctx = store->base_ctx;
    snap->n_motifs = viscum_runtime_extract_motifs(rt, snap->motifs, snap->labels, RUNTIME_MOTIF_CAPACITY);
}

/* Slot for a new worst snapshot (fill, then replace the lowest), or NULL. */
static snapshot_t *snapshot_worst_slot(snapshot_store_t *store, float score)
{
    if (store->n_worst < SNAP_WORST) {
        return &store->worst[store->n_worst++];
    }
    uint32_t low = 0u;
    for (uint32_t k = 1u; k < SNAP_WORST; k++) {
        if (store->worst[k].scores[METHOD_MODEL] < store->worst[low].scores[METHOD_MODEL]) {
            low = k;
        }
    }
    return (score > store->worst[low].scores[METHOD_MODEL]) ? &store->worst[low] : NULL;
}

bool snapshot_reset(snapshot_store_t *store, const trace_t *tr, uint32_t n_train, double t_first, const baseline_nn_t *nn)
{
    store->n_regular      = 0u;
    store->n_worst        = 0u;
    store->t_next_regular = t_first;

    /* --- Fan grid, baselines fitted on it --- */
    store->n_fan = (uint32_t)lroundf(SNAP_HORIZON_MAX / SNAP_HORIZON_STEP);
    if (store->n_fan == 0u || store->n_fan > BASE_MAX_HORIZONS || store->n_fan > RUNTIME_MAX_HORIZONS) {
        fprintf(stderr, "snapshots: %u fan steps (max BASE_MAX_HORIZONS %u, RUNTIME_MAX_HORIZONS %u)\n", store->n_fan, BASE_MAX_HORIZONS, RUNTIME_MAX_HORIZONS);
        return false;
    }
    for (uint32_t s = 1u; s <= store->n_fan; s++) {
        store->fan[s - 1u] = (float)s * SNAP_HORIZON_STEP;
    }
    return baselines_fit(&store->base, tr, n_train, store->fan, store->n_fan, nn);
}

void snapshot_offer(snapshot_store_t *store, const trace_t *tr, const viscum_runtime_t *rt, const viscum_pred_ctx_t *ctx, uint32_t i, const float *scores, const float *vs)
{
    if (tr->t[i] >= store->t_next_regular && store->n_regular < SNAP_MAX_REGULAR) {
        snapshot_capture(&store->regular[store->n_regular++], store, rt, ctx, i, scores, vs);
        store->t_next_regular = tr->t[i] + SNAP_PERIOD;
    }

    snapshot_t *slot = snapshot_worst_slot(store, scores[METHOD_MODEL]);
    if (slot != NULL) {
        snapshot_capture(slot, store, rt, ctx, i, scores, vs);
    }
}

/* Mass of central interval k (from the widest). */
static float interval_mass(uint32_t k)
{
    return 1.0f - 2.0f * EVAL_LEVEL_VALUES[k];
}

/* Write one fan line: central intervals at horizon h, widest first. */
static void fan_write_row(FILE *ffan, float h, const float *V_q)
{
    intervals_t iv;
    intervals_from_quantiles(&iv, V_q);
    fprintf(ffan, "%.6f", h);
    for (uint32_t b = 0u; b < N_INTERVALS; b++) {
        fprintf(ffan, " %.6f %.6f", iv.lo[b], iv.hi[b]);
    }
    fprintf(ffan, "\n");
}

/* Write the fan of method m over the grid, starting at p_now (h = 0). */
static void fan_write(FILE *ffan, uint32_t m, const snapshot_t *snap, const snapshot_store_t *store, model_runtime_t *mr, float p_now)
{
    float V_q[EVAL_LEVELS];

    fprintf(ffan, "%.6f", 0.0f);
    for (uint32_t c = 0u; c < 2u * N_INTERVALS; c++) {
        fprintf(ffan, " %.6f", p_now);
    }
    fprintf(ffan, "\n");

    /* --- Model: the whole fan in one call --- */
    if (m == METHOD_MODEL) {
        (void)model_runtime_predict(mr, &snap->ctx, store->fan, store->n_fan, EVAL_LEVEL_VALUES, EVAL_LEVELS);
    }

    /* --- Bands at every horizon (baselines: one prediction each) --- */
    for (uint32_t s = 0u; s < store->n_fan; s++) {
        if (m == METHOD_MODEL) {
            const float *q = model_runtime_V(mr, s);
            if (q == NULL) {
                continue;
            }
            fan_write_row(ffan, store->fan[s], q);
        } else {
            baseline_quantiles(&store->base, &snap->base_ctx, (baseline_id_t)(m - 1u), s, store->fan[s], EVAL_LEVEL_VALUES, EVAL_LEVELS, V_q, NULL);
            fan_write_row(ffan, store->fan[s], V_q);
        }
    }
    fprintf(ffan, "\n\n");  /* block separator */
}

/* Write one snapshot as one block in every snapshot file. */
static void snapshot_write(const snapshot_t *snap, const snapshot_store_t *store, const trace_t *tr, model_runtime_t *mr, FILE *ftr, FILE *fmo, FILE *const *ffan)
{
    double t_now = tr->t[snap->i];
    float p_now = snap->ctx.p_now;

    /* --- Trace around the instant --- */
    uint32_t j = snap->i;
    while (j > 0u && tr->t[j - 1u] >= t_now - SNAP_PAST) {
        j--;
    }
    for (; j < tr->n && tr->t[j] <= t_now + SNAP_HORIZON_MAX; j++) {
        fprintf(ftr, "%.6f %.6f\n", tr->t[j] - t_now, tr->p[j]);
    }

    /* --- Motif in progress (regime 0), then past motifs backwards from its start --- */
    const viscum_pred_ctx_t *ctx = &snap->ctx;
    float t_end = -ctx->elapsed;
    for (uint32_t k = 0u; k < ctx->n_prefix; k++) {
        float t = (ctx->n_prefix > 1u) ? t_end + ctx->elapsed * (float)k / (float)(ctx->n_prefix - 1u) : 0.0f;
        fprintf(fmo, "%.6f %.6f 0\n", t, ctx->prefix[k]);
    }
    fprintf(fmo, "\n");
    for (uint32_t k = snap->n_motifs; k-- > 0u && t_end > -SNAP_PAST;) {
        const viscum_motif_t *m = &snap->motifs[k];
        float t_start = t_end - m->duration;
        export_motif(fmo, t_start, m, snap->labels[k]);
        t_end = t_start;
    }

    /* --- Fans of every method --- */
    for (uint32_t m = 0u; m < N_METHODS; m++) {
        fan_write(ffan[m], m, snap, store, mr, p_now);
    }

    fprintf(ftr, "\n\n");
    fprintf(fmo, "\n");
}

/* Sort the worst snapshots by decreasing model score. */
static void snapshot_sort_worst(snapshot_store_t *store)
{
    snapshot_t *worst = store->worst;
    for (uint32_t a = 1u; a < store->n_worst; a++) {
        snapshot_t tmp = worst[a];
        uint32_t b = a;
        while (b > 0u && worst[b - 1u].scores[METHOD_MODEL] < tmp.scores[METHOD_MODEL]) {
            worst[b] = worst[b - 1u];
            b--;
        }
        worst[b] = tmp;
    }
}

/* Open index.csv: score columns, then VS columns, per method. */
static FILE *snapshot_index_open(void)
{
    FILE *f = report_fopen(export_path(SNAP_INDEX_FILE), NULL);
    if (f != NULL) {
        fprintf(f, "# id t kind(0 regular, 1 worst)");
        for (uint32_t m = 0u; m < N_METHODS; m++) {
            fprintf(f, " score_%s", method_name(m));
        }
        for (uint32_t m = 0u; m < N_METHODS; m++) {
            fprintf(f, " vs_%s", method_name(m));
        }
        fputc('\n', f);
    }
    return f;
}

/* Open the fan file of method m; columns named by mass: lo95 hi95 ... */
static FILE *fan_open(uint32_t m)
{
    char path[SNAP_PATH_LEN];
    (void)snprintf(path, sizeof(path), SNAP_FAN_FORMAT, method_name(m));
    FILE *f = report_fopen(export_path(path), NULL);
    if (f != NULL) {
        fprintf(f, "# h");
        for (uint32_t b = 0u; b < N_INTERVALS; b++) {
            double mass = 100.0 * (double)interval_mass(b);
            fprintf(f, " lo%g hi%g", mass, mass);
        }
        fputc('\n', f);
    }
    return f;
}

bool snapshot_export(snapshot_store_t *store, const trace_t *tr, model_runtime_t *mr)
{
    FILE *fid  = snapshot_index_open();
    FILE *ftr  = report_fopen(export_path(SNAP_TRACE_FILE), "# t p");
    FILE *fmo  = report_fopen(export_path(SNAP_MOTIFS_FILE), "# t p regime");
    FILE *ffan[N_METHODS];
    bool ok = (fid != NULL && ftr != NULL && fmo != NULL);
    for (uint32_t m = 0u; m < N_METHODS; m++) {
        ffan[m] = fan_open(m);
        ok = ok && (ffan[m] != NULL);
    }

    /* --- Regular, then worst first; one index.csv line each --- */
    if (ok) {
        snapshot_sort_worst(store);
        uint32_t n_regular = store->n_regular;
        for (uint32_t k = 0u; k < n_regular + store->n_worst; k++) {
            const snapshot_t *snap = (k < n_regular) ? &store->regular[k] : &store->worst[k - n_regular];
            fprintf(fid, "%u %.6f %u", k, trace_time_recorded(tr, snap->i), (k < n_regular) ? 0u : 1u);  /* recorded time */
            for (uint32_t m = 0u; m < N_METHODS; m++) {
                fprintf(fid, " %.6f", snap->scores[m]);
            }
            for (uint32_t m = 0u; m < N_METHODS; m++) {
                fprintf(fid, " %.6f", snap->vs[m]);
            }
            fprintf(fid, "\n");
            snapshot_write(snap, store, tr, mr, ftr, fmo, ffan);
        }
    }

    if (fid != NULL) fclose(fid);
    if (ftr != NULL) fclose(ftr);
    if (fmo != NULL) fclose(fmo);
    for (uint32_t m = 0u; m < N_METHODS; m++) {
        if (ffan[m] != NULL) fclose(ffan[m]);
    }
    return ok;
}
