/* ============================================================
 * main.c - Minimal demo of the Viscum model
 *
 * Points arrive one by one from read_power(t):
 *  1. training: the first TRAIN_DURATION seconds are cut into motifs, which give the regimes and the n-grams;
 *  2. prediction: the next points feed the runtime, which predicts the power at a few horizons every PREDICT_PERIOD.
 * ============================================================ */

#include <stdio.h>
#include <math.h>

#include "config_demo.h"
#include "viscum_runtime.h"
#include "viscum_training.h"

/* Return the power measured at time t: a sinusoid in this example. */
static float read_power(float t)
{
    return POWER_MEAN + POWER_AMPLITUDE * sinf(2.0f * (float)M_PI * t / POWER_PERIOD);
}

/* Large buffers: static, off the stack. */
static viscum_model_t  model;                                   /* trained model: regimes, n-grams, settings */
static viscum_ngram_t  ngrams[NGRAM_CAPACITY];                  /* n-gram table, referenced by the model */
static viscum_ngram_t  ngram_work[NGRAM_WORK_CAPACITY];         /* training: counting of every n-gram */
static viscum_motif_t  train_motifs[TRAIN_MOTIFS];              /* training: motifs of the training points */
static uint8_t         labels[TRAIN_MOTIFS];                    /* training: regime of each motif */
static float           feat[TRAIN_MOTIFS * VISCUM_FEAT_DIM];    /* training: features of each motif (k-means) */
static uint32_t        order[TRAIN_MOTIFS];                     /* training: work buffer of the exemplars */
static viscum_motif_t  motifs[RUNTIME_MOTIFS];                  /* runtime: last closed motifs (history) */
static viscum_sample_t samples[MOTIF_SAMPLES];                  /* points of the motif in progress (training, then runtime) */
static float           work[VISCUM_PRED_WORK_FLOATS(N_SAMPLES, N_HORIZONS)];  /* prediction: sampled paths */

int main(void)
{
    /* --- 1. Train the model on the first TRAIN_DURATION seconds --- */
    model.motif_cfg = (viscum_motif_cfg_t){
        .peak_thr   = PEAK_THRESHOLD,
        .max_dur    = MOTIF_MAX_DUR,
        .refractory = PEAK_REFRACTORY,
    };

    const viscum_pred_cfg_t pred_cfg = {
        .hist_order    = HIST_ORDER,
        .n_samples     = N_SAMPLES,
        .ngram_min_obs = NGRAM_MIN_OBS,
        .sigma         = PREFIX_SIGMA,
        .offset_tau    = OFFSET_TAU,
    };

    /* Init the predictor and the training motif detector */
    viscum_motif_detector_t det;
    if (!viscum_pred_init(&model.pred, &pred_cfg, ngrams, NGRAM_CAPACITY) || !viscum_motif_init(&det, &model.motif_cfg, train_motifs, TRAIN_MOTIFS, samples, MOTIF_SAMPLES)) {
        fprintf(stderr, "init failed\n");
        return 1;
    }

    /* Cut the training points into motifs */
    uint32_t step = 0u;
    float t = 0.0f;
    for (; t < TRAIN_DURATION; t = (float)(++step) * SAMPLE_PERIOD) {
        viscum_motif_update(&det, t, read_power(t), NULL);
    }

    /* Learn the regimes and the n-grams */
    uint32_t n_motifs = viscum_motif_count(&det);
    uint32_t n_regimes = viscum_train_regimes(&model.regimes, train_motifs, n_motifs, N_REGIMES, N_EXEMPLARS, DURATION_WEIGHT, false, labels, feat, order, NULL);
    viscum_train_ngrams(&model.pred, labels, n_motifs, ngram_work, NGRAM_WORK_CAPACITY);
    printf("trained: %u motifs, %u regimes\n\n", n_motifs, n_regimes);

    /* --- 2. Predict the power over the next RUN_DURATION seconds --- */
    viscum_runtime_t rt;
    if (n_regimes == 0u || !viscum_runtime_init(&rt, &model, motifs, RUNTIME_MOTIFS, samples, MOTIF_SAMPLES, RNG_SEED)) {
        fprintf(stderr, "training or runtime init failed\n");
        return 1;
    }

    /* Set the prediction horizons and quantile levels */
    const float horizons[N_HORIZONS] = HORIZON_VALUES;
    const float levels[N_LEVELS]     = LEVEL_VALUES;
    const uint32_t predict_steps     = (uint32_t)lroundf(PREDICT_PERIOD / SAMPLE_PERIOD);

    /* Feed the run points and predict every PREDICT_PERIOD */
    printf("%8s %8s %10s %10s %10s %10s\n", "t (s)", "h (s)", "q10", "q50", "q90", "actual");
    for (uint32_t k = 1u; t < TRAIN_DURATION + RUN_DURATION; t = (float)(++step) * SAMPLE_PERIOD, k++) {
        /* Feed the runtime (motif detection) */
        float p = read_power(t);
        viscum_runtime_update(&rt, t, p);
        if (k % predict_steps != 0u) {
            continue;
        }

        float V_q[N_HORIZONS * N_LEVELS];
        float A_q[N_HORIZONS * N_LEVELS];
        uint32_t n_reached[N_HORIZONS];

        /* Predict at every horizon */
        viscum_pred_ctx_t ctx;
        if (!viscum_runtime_build_ctx(&rt, &ctx) || !viscum_runtime_predict(&rt, &ctx, horizons, N_HORIZONS, levels, N_LEVELS, work, V_q, A_q, n_reached)) {
            continue;
        }

        /* Print the predicted quantiles and the actual power */
        for (uint32_t h = 0u; h < N_HORIZONS && n_reached[h] > 0u; h++) {
            const float *q = &V_q[h * N_LEVELS];
            printf("%8.2f %8.2f %10.2f %10.2f %10.2f %10.2f\n", t, horizons[h], q[0], q[1], q[2], read_power(t + horizons[h]));
        }
    }
    return 0;
}
