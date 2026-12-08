/* ============================================================
 * main.c - Device application: prediction on a replayed trace
 *
 * Replays the start of the test part (replay_data.h) as fast as possible through the exported model and the baselines; each replay period, every method predicts at every horizon.
 * DEFAULT_RUNS runs, run k seeded RUN_SEED(k) (run 0: RNG_SEED, as prepare).
 * Console:
 *  - per run: mean time and count of every marker code (measure.py);
 *  - score table (metrics.h);
 *  - prediction cost per method (time, RAM, stack peak): multi (every horizon and level) and unit (one horizon, one level);
 *  - cost of the model task decisions recorded by prepare (tasks_data.h), and the choices differing from the host in run 0.
 * Scores and costs: mean ± std over the runs (run_stat.h).
 * Each timed call and each run start is marked on GPIO for the energy (config_target.h); the supply voltage is read once.
 * ============================================================ */

#include <string.h>
#include <math.h>

#include <zephyr/kernel.h>
#include <zephyr/sys/printk.h>
#include <zephyr/timing/timing.h>
#include <zephyr/drivers/adc.h>
#include <zephyr/dt-bindings/adc/nrf-saadc.h>
#include <hal/nrf_gpio.h>

#include "config_target.h"
#include "metrics.h"                /* eval/shared/ */
#include "run_stat.h"
#include "viscum_data.h"
#include "replay_data.h"
#include "baselines_data.h"
#include "tasks_data.h"

static const float ONE_LEVEL[1] = {UNIT_LEVEL};

/* Legend of the metrics table of the console. */
static const char METRICS_LEGEND[] =
    "cover: share of the truths outside the 95 % interval (5 % when reliable).\n"
    "sharp: width of the 95 % interval.\n"
    "sharp, PL: normalised by the training range.\n"
    "PL: mean pinball loss of the quantiles.\n"
    "skill: gain of the PL vs persistence (positive: better than persistence).\n";

static const float REPLAY_HORIZONS[N_REPLAY_HORIZONS] = REPLAY_HORIZON_VALUES;

static viscum_motif_t     motifs[RUNTIME_MOTIF_CAPACITY];          /* runtime storage, as the host evaluation */
static viscum_sample_t    motif_buf[RUNTIME_BUF_CAPACITY];

static viscum_runtime_t   rt;
static float              V_q[N_REPLAY_HORIZONS * EVAL_LEVELS];   /* quantiles of a prediction */
static float              A_q[N_REPLAY_HORIZONS * EVAL_LEVELS];   /* predicted (timed), not scored */
static uint32_t           n_reached[N_REPLAY_HORIZONS];
static float              V_one, A_one;                                    /* unit prediction (timed only) */
static uint32_t           n_reached_one;
static float              pred_work[VISCUM_PRED_WORK_FLOATS(VISCUM_PRED_MAX_SAMPLES, N_REPLAY_HORIZONS)];
static baseline_context_t base_ctx;

/* Intervals of the last prediction (n = 0: none) and truth, per horizon. */
static intervals_t value_iv[N_REPLAY_HORIZONS];
static bool        truth_ok[N_REPLAY_HORIZONS];
static float       p_true[N_REPLAY_HORIZONS];

static eval_metrics_t metrics[N_METHODS][N_REPLAY_HORIZONS];      /* scores of the current run */

/* Metrics of the table, per horizon and method: one value per run. */
enum { STAT_COVER = 0, STAT_SHARP, STAT_PL, STAT_SKILL, N_METRIC_STATS };
static run_stat_t metric_stats[N_REPLAY_HORIZONS][N_METHODS][N_METRIC_STATS];

/* Cost of the predictions of a method in the current run. */
typedef struct {
    uint32_t n_pred;
    uint64_t ns_sum, ns_max;
    uint32_t stack_sum, stack_max;
} cost_t;

/* Cost over the runs: per-run means, overall maxima, calls of a run. */
typedef struct {
    run_stat_t time_us;
    run_stat_t stack;
    uint64_t   ns_max;
    uint32_t   stack_max;
    uint32_t   n_pred;
} cost_stats_t;

static cost_t costs_multi[N_METHODS];  /* multi: every horizon and level at once */
static cost_t costs_unit[N_METHODS];   /* unit: one horizon, ONE_LEVEL */
static cost_stats_t stats_multi[N_METHODS], stats_unit[N_METHODS];

/* Replay of the model decisions of one task: next decision, choices differing from the host (run 0: host seed), cost. */
typedef struct {
    const task_data_t *data;
    uint32_t                  next;
    uint32_t                  differ;
    uint32_t                  differ_first;     /* in run 0 */
    cost_t                    cost;
    cost_stats_t              stats;
} task_replay_t;

static task_grid_t   ckpt_grid;
static task_grid_t     tx_grid;
static task_replay_t ckpt_rp, tx_rp;
static float         task_paths[VISCUM_PRED_PATH_FLOATS(VISCUM_PRED_MAX_SAMPLES, TASK_MAX_HORIZONS)];
static task_model_t  task_tm;

/* Stack peak of a prediction: paint the free stack below the caller before, find the deepest overwritten word after.
 * Inlined to run in the caller's frame.
 * Includes interrupt exception frames (upper bound). */

/* Return the stack pointer of the caller. */
static ALWAYS_INLINE uintptr_t stack_pointer(void)
{
    uintptr_t sp;
    __asm__ volatile ("mov %0, sp" : "=r"(sp));
    return sp;
}

/* Paint the free stack below sp with STACK_PAINT. */
static ALWAYS_INLINE void stack_paint(uintptr_t sp)
{
    volatile uint32_t *w = (volatile uint32_t *)k_current_get()->stack_info.start;
    for (; (uintptr_t)w < sp; w++) {
        *w = STACK_PAINT;
    }
}

/* Return the stack peak below sp (bytes). */
static ALWAYS_INLINE uint32_t stack_peak(uintptr_t sp)
{
    const volatile uint32_t *w = (const volatile uint32_t *)k_current_get()->stack_info.start;
    while ((uintptr_t)w < sp && *w == STACK_PAINT) {
        w++;
    }
    return (uint32_t)(sp - (uintptr_t)w);
}

/* Energy markers: the window pin and the code pins (config_target.h). */
_Static_assert(N_METHODS <= MARK_METHOD_RUN && MARK_METHOD_RUN < (1u << MARK_METHOD_BITS), "MARK_METHOD_BITS too small for N_METHODS and the run marker (config_target.h)");
_Static_assert(DEFAULT_RUNS >= 1u, "DEFAULT_RUNS: one run at least (config_shared.h)");
_Static_assert(MARK_PIN_CODE + MARK_CODE_BITS <= MARK_PORT_PINS, "marker pins beyond the GPIO port (config_target.h)");

static NRF_GPIO_Type *mark_port;

/* Configure the window pin and the code pins as outputs, low. */
static void mark_init(void)
{
    uint32_t pin = NRF_GPIO_PIN_MAP(MARK_GPIO_PORT, MARK_PIN_WINDOW);
    mark_port = nrf_gpio_pin_port_decode(&pin);
    nrf_gpio_port_out_clear(mark_port, (1u << MARK_PIN_WINDOW) | MARK_CODE_MASK);
    nrf_gpio_cfg_output(NRF_GPIO_PIN_MAP(MARK_GPIO_PORT, MARK_PIN_WINDOW));
    for (uint32_t b = 0u; b < MARK_CODE_BITS; b++) {
        nrf_gpio_cfg_output(NRF_GPIO_PIN_MAP(MARK_GPIO_PORT, MARK_PIN_CODE + b));
    }
}

/* Set the code pins to code, then raise the window.
 * Inlined (timed calls). */
static ALWAYS_INLINE void mark_raise(uint32_t code)
{
    nrf_gpio_port_out_clear(mark_port, MARK_CODE_MASK);
    nrf_gpio_port_out_set(mark_port, code << MARK_PIN_CODE);
    nrf_gpio_port_out_set(mark_port, 1u << MARK_PIN_WINDOW);
}

/* Mark the start of a run: window high for MARK_RUN_US, code MARK_METHOD_RUN. */
static void mark_run(void)
{
    mark_raise(MARK_CODE(MARK_METHOD_RUN, MARK_BLOCK_MULTI));
    k_busy_wait(MARK_RUN_US);
    nrf_gpio_port_out_clear(mark_port, 1u << MARK_PIN_WINDOW);
}

/* Return the supply voltage (mV) from the SAADC on VDD, 0 if unavailable. */
static uint32_t supply_mv(void)
{
    /* One oversampled conversion of VDD */
    const struct device *adc = DEVICE_DT_GET(DT_NODELABEL(adc));
    const struct adc_channel_cfg cfg = {
        .gain             = VDD_ADC_GAIN,
        .reference        = ADC_REF_INTERNAL,
        .acquisition_time = ADC_ACQ_TIME(ADC_ACQ_TIME_MICROSECONDS, VDD_ADC_ACQ_US),
        .channel_id       = VDD_ADC_CHANNEL,
        .input_positive   = NRF_SAADC_VDD,
    };
    int16_t raw;
    const struct adc_sequence seq = {
        .channels     = BIT(VDD_ADC_CHANNEL),
        .buffer       = &raw,
        .buffer_size  = sizeof(raw),
        .resolution   = VDD_ADC_RESOLUTION,
        .oversampling = VDD_ADC_OVERSAMPLING,
    };

    /* Convert, then scale the raw value to mV */
    if (!device_is_ready(adc) || adc_channel_setup(adc, &cfg) != 0 || adc_read(adc, &seq) != 0) {
        return 0u;
    }
    int32_t mv = raw;
    if (adc_raw_to_millivolts(adc_ref_internal(adc), cfg.gain, seq.resolution, &mv) != 0 || mv < 0) {
        return 0u;
    }
    return (uint32_t)mv;
}

/* Measure of one prediction: probe_start paints the stack, raises the coded window, starts the counter; probe_stop reads it, lowers the window, adds the cost.
 * Inlined (caller's frame). */
typedef struct {
    uintptr_t sp;
    timing_t  start;
} probe_t;

static ALWAYS_INLINE void probe_start(probe_t *pr, uint32_t code)
{
    pr->sp = stack_pointer();
    stack_paint(pr->sp);
    mark_raise(code);
    pr->start = timing_counter_get();
}

static ALWAYS_INLINE void probe_stop(probe_t *pr, cost_t *c)
{
    timing_t end = timing_counter_get();
    nrf_gpio_port_out_clear(mark_port, 1u << MARK_PIN_WINDOW);
    uint32_t stack = stack_peak(pr->sp);
    uint64_t ns = timing_cycles_to_ns(timing_cycles_get(&pr->start, &end));

    c->n_pred++;
    c->ns_sum += ns;
    c->ns_max = (ns > c->ns_max) ? ns : c->ns_max;
    c->stack_sum += stack;
    c->stack_max = (stack > c->stack_max) ? stack : c->stack_max;
}

/* Pop the next decision of a task at replayed sample i, NULL if none. */
static const task_decision_t *task_replay_next(task_replay_t *tr, uint32_t i)
{
    if (tr->next >= tr->data->n_decisions || tr->data->decisions[tr->next].i > i) {
        return NULL;
    }
    return &tr->data->decisions[tr->next++];
}

/* Replay the model decisions of both tasks at replayed sample i, timed. */
static void replay_decisions(uint32_t i)
{
    probe_t pr;

    /* Replay the checkpointing decisions */
    for (const task_decision_t *dec; (dec = task_replay_next(&ckpt_rp, i)) != NULL;) {
        probe_start(&pr, MARK_CODE(METHOD_MODEL, MARK_BLOCK_CKPT));
        bool predicted;
        bool checkpoint = ckpt_decide_model(&ckpt_grid, &task_tm, dec->e, dec->progress, &predicted);
        probe_stop(&pr, &ckpt_rp.cost);
        ckpt_rp.differ += (!predicted || checkpoint != (dec->choice != 0u)) ? 1u : 0u;   /* all predicted on the host */
    }

    /* Replay the transmission decisions (slots committed at an announcement) */
    for (const task_decision_t *dec; (dec = task_replay_next(&tx_rp, i)) != NULL;) {
        probe_start(&pr, MARK_CODE(METHOD_MODEL, MARK_BLOCK_TX));
        tx_plan_t plan = tx_decide_model(&tx_grid, &task_tm, dec->e);
        probe_stop(&pr, &tx_rp.cost);
        tx_rp.differ += (tx_plan_pack(&plan) != dec->choice) ? 1u : 0u;
    }
}

/* Value of the trace horizon after sample i (linear interpolation, as trace_truth in trace.h); false beyond the replay. */
static bool replay_truth(const replay_t *rp, uint32_t i, float horizon, float *p_end_out)
{
    /* Find the interval holding t_end */
    float t_end = rp->samples[i].t + horizon;
    while (i + 1u < rp->n_samples && rp->samples[i + 1u].t <= t_end) {
        i++;
    }
    if (i + 1u >= rp->n_samples) {
        return false;
    }

    /* Interpolate the value at t_end */
    const viscum_sample_t *a = &rp->samples[i], *b = &rp->samples[i + 1u];
    float dt = b->t - a->t;
    float u = (dt > 0.0f) ? (t_end - a->t) / dt : 0.0f;
    *p_end_out = a->p + u * (b->p - a->p);
    return true;
}

/* Quantiles of baseline id at replay horizons h0..h1 - 1 into V and A (at (h - h0) * n_levels).
 * Not inlined: timed as a call. */
static __noinline void predict_baseline(baseline_id_t id, uint32_t h0, uint32_t h1, const float *levels, uint32_t n_levels, float *V, float *A)
{
    for (uint32_t h = h0; h < h1; h++) {
        baseline_quantiles(&baselines_data, &base_ctx, id, h, REPLAY_HORIZONS[h], levels, n_levels, &V[(h - h0) * n_levels], &A[(h - h0) * n_levels]);
    }
}

/* Build the intervals of V_q per horizon; none where no path reached (reached NULL: baselines, always predicting). */
static void quantile_intervals(const uint32_t *reached)
{
    for (uint32_t h = 0u; h < N_REPLAY_HORIZONS; h++) {
        bool ok = (reached == NULL || reached[h] > 0u);
        intervals_from_quantiles(&value_iv[h], ok ? &V_q[h * EVAL_LEVELS] : NULL);
    }
}

/* Score the intervals of method m at every horizon with a truth. */
static void score_method(uint32_t m, float p_range)
{
    for (uint32_t h = 0u; h < N_REPLAY_HORIZONS; h++) {
        if (!truth_ok[h] || value_iv[h].n == 0u) {
            continue;
        }
        (void)metric_score(&metrics[m][h], &value_iv[h], p_true[h], p_range);
    }
}

/* Print " mean ± std" of s right-aligned in width columns (mean alone with fewer than two runs), with format conv. */
static void print_stat(const run_stat_t *s, const char *conv, int width)
{
    char mean[CONSOLE_CELL_MAX], std[CONSOLE_CELL_MAX], cell[2u * CONSOLE_CELL_MAX + 4u];
    (void)snprintk(mean, sizeof(mean), conv, run_stat_mean(s));
    if (s->n >= 2u) {
        (void)snprintk(std, sizeof(std), conv, run_stat_std(s));
        (void)snprintk(cell, sizeof(cell), "%s ± %s", mean, std);
        width++;                        /* "±": two bytes, one column */
    } else {
        (void)snprintk(cell, sizeof(cell), "%s", mean);
    }
    printk(" %*s", width, cell);
}

/* Add the run metrics to metric_stats (horizons where the model and persistence predicted), then clear them. */
static void accumulate_metrics(void)
{
    for (uint32_t h = 0u; h < N_REPLAY_HORIZONS; h++) {
        if (metrics[METHOD_MODEL][h].n_eval > 0u && metrics[METHOD_PERSIST][h].n_eval > 0u) {
            mean_metrics_t ref = metric_means(&metrics[METHOD_PERSIST][h]);   /* persistence: reference of the skill */
            for (uint32_t m = 0u; m < N_METHODS; m++) {
                mean_metrics_t mm = metric_means(&metrics[m][h]);
                run_stat_t *st = metric_stats[h][m];
                run_stat_add(&st[STAT_COVER], mm.cover);
                run_stat_add(&st[STAT_SHARP], mm.sharp);
                run_stat_add(&st[STAT_PL], mm.pl);
                run_stat_add(&st[STAT_SKILL], metric_skill(mm.pl, ref.pl));
            }
        }
    }
    (void)memset(metrics, 0, sizeof(metrics));
}

/* Add the cost c of the current run to s, then clear it. */
static void accumulate_cost(cost_t *c, cost_stats_t *s)
{
    if (c->n_pred > 0u) {
        run_stat_add(&s->time_us, (double)c->ns_sum / (double)c->n_pred / 1000.0);
        run_stat_add(&s->stack, (double)c->stack_sum / (double)c->n_pred);
    }
    s->ns_max = (c->ns_max > s->ns_max) ? c->ns_max : s->ns_max;
    s->stack_max = (c->stack_max > s->stack_max) ? c->stack_max : s->stack_max;
    s->n_pred = c->n_pred;
    (void)memset(c, 0, sizeof(*c));
}

/* Print the mean time (ns) and the count of the calls c of one marker code, if any. */
static void report_run_code(uint32_t code, const cost_t *c)
{
    if (c->n_pred > 0u) {
        printk(" %u:%u:%u", (unsigned)code, (unsigned)(c->ns_sum / c->n_pred), (unsigned)c->n_pred);
    }
}

/* Print "target: run k" then code:mean ns:count per called marker code (measure.py). */
static void report_run(uint32_t k)
{
    printk("target: run %u", (unsigned)k);
    for (uint32_t m = 0u; m < N_METHODS; m++) {
        report_run_code(MARK_CODE(m, MARK_BLOCK_MULTI), &costs_multi[m]);
        report_run_code(MARK_CODE(m, MARK_BLOCK_UNIT), &costs_unit[m]);
    }
    report_run_code(MARK_CODE(METHOD_MODEL, MARK_BLOCK_CKPT), &ckpt_rp.cost);
    report_run_code(MARK_CODE(METHOD_MODEL, MARK_BLOCK_TX), &tx_rp.cost);
    printk("\n");
}

/* Print the metrics table, every method: mean ± std over the runs. */
static void report_metrics(void)
{
    printk("\n%s", METRICS_LEGEND);
    printk(" horizon  method       | %13s %13s %19s %13s\n", "cover %", "sharp %", "PL", "skill %");
    for (uint32_t h = 0u; h < N_REPLAY_HORIZONS; h++) {
        if (metric_stats[h][METHOD_MODEL][STAT_PL].n == 0u) {
            continue;
        }
        printk(" %6.2f s\n", (double)REPLAY_HORIZONS[h]);
        for (uint32_t m = 0u; m < N_METHODS; m++) {
            const run_stat_t *st = metric_stats[h][m];
            printk("          %-12s |", method_name(m));
            print_stat(&st[STAT_COVER], "%.2f", 13);
            print_stat(&st[STAT_SHARP], "%.1f", 13);
            print_stat(&st[STAT_PL], "%.4g", 19);
            print_stat(&st[STAT_SKILL], "%.1f", 13);
            printk("\n");
        }
    }
}

/* RAM of method m (bytes) besides its stack peak: *state, updated with every sample, and *buffers of one prediction (used part; the static model buffers are sized by VISCUM_PRED_MAX_SAMPLES). */
static void method_ram(uint32_t m, uint32_t n_horizons, uint32_t n_levels, uint32_t *state, uint32_t *buffers)
{
    /* Model: runtime and motif storage; context, work, outputs */
    if (m == METHOD_MODEL) {
        *state   = viscum_runtime_memory(&rt);
        *buffers = (uint32_t)(sizeof(viscum_pred_ctx_t) + VISCUM_PRED_WORK_FLOATS(rt.model->pred.cfg.n_samples, n_horizons) * sizeof(float) + n_horizons * (2u * n_levels * sizeof(float) + sizeof(uint32_t)));
        return;
    }

    /* Baseline: state = RAM - scratch */
    baseline_id_t id = (baseline_id_t)(m - 1u);
    uint32_t rom, ram;
    uint32_t scratch = baseline_scratch(&baselines_data, id);
    baseline_memory(&baselines_data, id, &rom, &ram);
    *state   = ram - scratch;
    *buffers = scratch + (uint32_t)(n_horizons * 2u * n_levels * sizeof(float));   /* scratch, outputs */
}

/* Print one cost line: indented name, then time, state, buffers, stack and RAM (mean ± std over the runs, max), calls of a run. */
static void report_cost_line(uint32_t indent, const char *name, const cost_stats_t *s, uint32_t state, uint32_t buffers)
{
    run_stat_t ram = s->stack;              /* RAM of a run: state + buffers + mean stack peak */
    ram.mean += (double)(state + buffers);
    printk("%*s%-*s |", (int)indent, "", (int)(CONSOLE_LABEL_WIDTH - indent), name);
    print_stat(&s->time_us, "%.1f", 15);
    printk(" %8u | %9u %11u", (unsigned)(s->ns_max / 1000u), (unsigned)state, (unsigned)buffers);
    print_stat(&s->stack, "%.0f", 14);
    printk(" %7u |", (unsigned)s->stack_max);
    print_stat(&ram, "%.0f", 14);
    printk(" %7u | %5u\n", (unsigned)(state + buffers + s->stack_max), (unsigned)s->n_pred);
}

/* Print the cost lines of s[N_METHODS], one per method. */
static void report_cost_rows(const cost_stats_t *s, uint32_t n_horizons, uint32_t n_levels)
{
    for (uint32_t m = 0u; m < N_METHODS; m++) {
        uint32_t state, buffers;
        method_ram(m, n_horizons, n_levels, &state, &buffers);
        report_cost_line(10u, method_name(m), &s[m], state, buffers);
    }
}

/* Print the cost line of task rp if it has decisions; buffers: context, path harvests, decay scratch (tasks.h). */
static void report_task_row(const char *name, const task_replay_t *rp, uint32_t n_horizons)
{
    if (rp->data->n_decisions == 0u) {
        return;
    }
    uint32_t buffers = (uint32_t)(sizeof(viscum_pred_ctx_t) + (VISCUM_PRED_PATH_FLOATS(rt.model->pred.cfg.n_samples, n_horizons) + n_horizons) * sizeof(float));
    report_cost_line(1u, name, &rp->stats, viscum_runtime_memory(&rt), buffers);
}

/* Print a cost table header (widths of report_cost_line). */
static void report_cost_header(const char *label)
{
    printk("%-*s | %15s %8s | %9s %11s %14s %7s | %14s %7s | %5s\n", (int)CONSOLE_LABEL_WIDTH, label, "time mean (us)", "max (us)",
           "state (B)", "buffers (B)", "stack mean (B)", "max (B)", "RAM mean (B)", "max (B)", "count");
}

/* Print the cost tables: unit and multi predictions per method, then the model task decisions. */
static void report_costs(void)
{
    printk("RAM: state (updated with every sample) + buffers of a prediction (used part) + its stack peak.\n");
    printk("mean: mean of a run, mean ± std over the runs; max: over every run; count: calls of a run.\n");
    report_cost_header(" prediction  method");
    printk(" unit (1 level)\n");
    report_cost_rows(stats_unit, 1u, 1u);
    printk(" multi (%u levels)\n", (unsigned)EVAL_LEVELS);
    report_cost_rows(stats_multi, N_REPLAY_HORIZONS, EVAL_LEVELS);
    if (ckpt_rp.data->n_decisions > 0u || tx_rp.data->n_decisions > 0u) {
        printk("\ndecisions of the model: ckpt checkpointing (up to %u horizons), tx slots of an announcement (%u horizons).\n",
               (unsigned)ckpt_grid.n_horizons, (unsigned)tx_grid.n_horizons);
        report_cost_header(" decision");
        report_task_row("ckpt", &ckpt_rp, ckpt_grid.n_horizons);
        report_task_row("tx", &tx_rp, tx_grid.n_horizons);
    }
}

/* Replay the trace once, the model seeded with seed: update every predictor per sample, replay the task decisions, and each period predict, score and time every method.
 * False if the runtime cannot start. */
static bool replay_run(const replay_t *rp, uint32_t seed, float p_range)
{
    /* --- Start everything cold, mark the run start --- */
    if (!viscum_runtime_init(&rt, &viscum_model, motifs, RUNTIME_MOTIF_CAPACITY, motif_buf, RUNTIME_BUF_CAPACITY, seed)) {
        return false;
    }
    baseline_context_fresh(&base_ctx, rp->samples[0].p);    /* the replay starts a test block: cold */
    ckpt_rp.next = tx_rp.next = 0u;
    ckpt_rp.differ = tx_rp.differ = 0u;
    mark_run();

    /* --- Replay the trace, predict every period with every method --- */
    float next = rp->samples[0].t;
    for (uint32_t i = 0u; i < rp->n_samples; i++) {
        /* Feed sample i, replay the task decisions */
        viscum_runtime_update(&rt, rp->samples[i].t, rp->samples[i].p);
        baseline_context_update(&base_ctx, &baselines_data, rp->samples[i].p);
        replay_decisions(i);

        /* Next period with a valid context: truth at every horizon */
        viscum_pred_ctx_t ctx;
        if (rp->samples[i].t < next || !viscum_runtime_build_ctx(&rt, &ctx)) {
            continue;
        }
        next += REPLAY_PERIOD;
        for (uint32_t h = 0u; h < N_REPLAY_HORIZONS; h++) {
            truth_ok[h] = replay_truth(rp, i, REPLAY_HORIZONS[h], &p_true[h]);
        }

        /* Model at every horizon and level, scored; the context is rebuilt in the timed part, as in the task decisions */
        probe_t pr;
        probe_start(&pr, MARK_CODE(METHOD_MODEL, MARK_BLOCK_MULTI));
        if (!viscum_runtime_build_ctx(&rt, &ctx) || !viscum_runtime_predict(&rt, &ctx, REPLAY_HORIZONS, N_REPLAY_HORIZONS, EVAL_LEVEL_VALUES, EVAL_LEVELS, pred_work, V_q, A_q, n_reached)) {
            (void)memset(n_reached, 0, sizeof(n_reached));
        }
        probe_stop(&pr, &costs_multi[METHOD_MODEL]);
        quantile_intervals(n_reached);
        score_method(METHOD_MODEL, p_range);

        /* Baselines at every horizon and level, scored */
        for (uint32_t m = METHOD_PERSIST; m < N_METHODS; m++) {
            probe_start(&pr, MARK_CODE(m, MARK_BLOCK_MULTI));
            predict_baseline((baseline_id_t)(m - 1u), 0u, N_REPLAY_HORIZONS, EVAL_LEVEL_VALUES, EVAL_LEVELS, V_q, A_q);
            probe_stop(&pr, &costs_multi[m]);
            quantile_intervals(NULL);
            score_method(m, p_range);
        }

        /* Unit predictions (one horizon, ONE_LEVEL), every method: timed, not scored */
        for (uint32_t h = 0u; h < N_REPLAY_HORIZONS; h++) {
            probe_start(&pr, MARK_CODE(METHOD_MODEL, MARK_BLOCK_UNIT));
            (void)(viscum_runtime_build_ctx(&rt, &ctx) && viscum_runtime_predict(&rt, &ctx, &REPLAY_HORIZONS[h], 1u, ONE_LEVEL, 1u, pred_work, &V_one, &A_one, &n_reached_one));
            probe_stop(&pr, &costs_unit[METHOD_MODEL]);
            for (uint32_t m = METHOD_PERSIST; m < N_METHODS; m++) {
                probe_start(&pr, MARK_CODE(m, MARK_BLOCK_UNIT));
                predict_baseline((baseline_id_t)(m - 1u), h, h + 1u, ONE_LEVEL, 1u, &V_one, &A_one);
                probe_stop(&pr, &costs_unit[m]);
            }
        }
    }
    return true;
}

int main(void)
{
    /* --- Check and init the replay, model, baselines and task grids --- */
    const replay_t *rp = &replay_data;
    const viscum_model_t *model = &viscum_model;
    if (rp->n_samples == 0u || baselines_data.n_horizons != N_REPLAY_HORIZONS ||
        !viscum_runtime_init(&rt, model, motifs, RUNTIME_MOTIF_CAPACITY, motif_buf, RUNTIME_BUF_CAPACITY, RNG_SEED) ||
        !task_grids_init(&ckpt_grid, &tx_grid)) {
        printk("target: invalid replay, model, baselines or task grids\n");
        return 0;
    }
    ckpt_rp.data = &tasks_data.ckpt;
    tx_rp.data = &tasks_data.tx;
    task_tm = (task_model_t){ .rt = &rt, .paths = task_paths };
    const float p_range = metric_range(model->pred.p_min, model->pred.p_max);

    /* --- Start timing and markers, print the settings and supply voltage --- */
    timing_init();
    timing_start();
    mark_init();

    printk("target: replay on %s: %u samples (%.1f s), %u horizons, a prediction every %.2f s, %u methods, %u runs\n",
           CONFIG_BOARD_TARGET, (unsigned)rp->n_samples,
           (double)(rp->samples[rp->n_samples - 1u].t - rp->samples[0].t),
           (unsigned)N_REPLAY_HORIZONS, (double)REPLAY_PERIOD, (unsigned)N_METHODS, (unsigned)DEFAULT_RUNS);
    printk("target: vdd %u mV\n", (unsigned)supply_mv());     /* 0: unavailable */
    printk("------------------------------------------------\n");

    /* --- DEFAULT_RUNS replays, run k seeded RUN_SEED(k); accumulate scores and costs --- */
    for (uint32_t k = 0u; k < DEFAULT_RUNS; k++) {
        if (!replay_run(rp, RUN_SEED(k), p_range)) {
            printk("target: invalid runtime: it cannot start\n");
            return 0;
        }
        report_run(k);
        if (k == 0u) {
            ckpt_rp.differ_first = ckpt_rp.differ;
            tx_rp.differ_first = tx_rp.differ;
        }
        accumulate_metrics();
        for (uint32_t m = 0u; m < N_METHODS; m++) {
            accumulate_cost(&costs_multi[m], &stats_multi[m]);
            accumulate_cost(&costs_unit[m], &stats_unit[m]);
        }
        accumulate_cost(&ckpt_rp.cost, &ckpt_rp.stats);
        accumulate_cost(&tx_rp.cost, &tx_rp.stats);
    }
    timing_stop();
    printk("------------------------------------------------\n");

    /* --- Print the summary, the metrics and the costs --- */
    printk("target: %u predictions (%u horizons each) per method and run\n", (unsigned)stats_multi[METHOD_MODEL].n_pred, (unsigned)N_REPLAY_HORIZONS);
    printk("target: task decisions of the model replayed per run: %u checkpointing (%u differ from the host in run 0), "
           "%u transmission (%u differ from the host in run 0)\n",
           (unsigned)ckpt_rp.next, (unsigned)ckpt_rp.differ_first, (unsigned)tx_rp.next, (unsigned)tx_rp.differ_first);
    report_metrics();
    report_costs();
    printk("target: done\n");       /* end of the console output (run.py) */
    return 0;
}
