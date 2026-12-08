/* ============================================================
 * config_downstream.h - Task simulation settings (see also config_host.h and, for the task scenarios, config_shared.h).
 *  1. Settings: free choices.
 *  2. Fixed constants: policy indices, export codes and formats (read by the Gnuplot and Python scripts), paths.
 * ============================================================ */

#ifndef CONFIG_DOWNSTREAM_H
#define CONFIG_DOWNSTREAM_H

#include "config_host.h"            /* eval/host/common/ */

/* ============================================================
 * 1. SETTINGS
 * ============================================================ */

/* ---------------- Utility of the transmission (simulation.h) ----------------
 * U(lambda) = (served - lambda * broken) / oracle served (%): lambda prices a broken promise in served slots. */
#define TX_UTIL_LAMBDA_MAX  6.0f         /* largest exported lambda */
#define TX_UTIL_STEPS       60u          /* lambda steps from 0 (STEPS + 1 points) */

/* ---------------- Net slots of the transmission (simulation.h) ----------------
 * net(lambda) = served - lambda * broken; per net = harvested energy / net.
 * Write lambdas as plain numbers: they are stringified into column titles. */
#define TX_NET_LAMBDA_A     1            /* a broken promise cancels a served slot */
#define TX_NET_LAMBDA_B     2            /* second column pair */

/* ---------------- Decision costs ---------------- */
/* Model decision energy (uJ) when ENERGY_FILE lacks the task. */
#define DEFAULT_CKPT_DECIDE_ENERGY  0.0f
#define DEFAULT_TX_DECIDE_ENERGY    0.0f
#define ENERGY_LINE_MAX     256u         /* longest line of ENERGY_FILE */
#define ENERGY_FIELD_WIDTH  31           /* max block name chars (no suffix: stringified) */

/* ---------------- Figures (figures.h) ---------------- */
#define CKPT_PLOT_WINDOWS   4u           /* checkpointing: windows kept   */
#define CKPT_PLOT_SPAN      20.0f        /* length of a window (s)        */
#define CKPT_PLOT_ALIGN_TOL 0.01f        /* same stored energy within this share of CKPT_E_MAX */
#define CKPT_PLOT_ALIGN_SPAN 0.9f        /* max share of a window before the decision */
#define CKPT_LOG_EVENTS     65536u       /* max events recorded           */
#define TX_PLOT_ANNOUNCES   6u           /* transmission: announcements kept */
#define TX_PLOT_PAST        1.0f         /* trace shown before an announcement (s) */
#define TX_LOG_ANNOUNCES    4096u        /* max announcements recorded */

/* ============================================================
 * 2. FIXED CONSTANTS
 * ============================================================ */

#define STRINGIFY_(x)       #x
#define STRINGIFY(x)        STRINGIFY_(x)

#define MODEL_NAME          "model"      /* model policy name in the reports */

/* ---------------- Checkpointing policies (simulation.h) ---------------- */
/* Result table indices: reactive policies, then model and oracle. */
#define CKPT_NEVER          0u
#define CKPT_ALWAYS         1u
#define CKPT_MODEL          2u
#define CKPT_ORACLE         3u
#define N_CKPT_POLICIES     4u

/* Event codes of a recorded run (plots/plot_ckpt.gp). */
#define CKPT_EV_NEEDED      0u           /* checkpoint, the task would have failed */
#define CKPT_EV_USELESS     1u           /* checkpoint, the task would have ended */
#define CKPT_EV_GO_ON       2u           /* no checkpoint, the task ends  */
#define CKPT_EV_MISSED      3u           /* no checkpoint, the task fails */
#define CKPT_EV_FAIL        4u           /* brown-out                     */
#define CKPT_EV_DONE        5u           /* task completed                */
#define CKPT_EV_ON          6u           /* restart after a failure       */

/* Device state codes of ckpt_spans.csv (plot_ckpt.gp, paper.py). */
#define CKPT_SPAN_OFF       0u           /* off, recharging               */
#define CKPT_SPAN_USEFUL    1u           /* computation saved or completed */
#define CKPT_SPAN_LOST      2u           /* computation lost to a failure */

/* Break-even unsaved progress (s) before deciding to checkpoint: below it, checkpoint + restore cost more than they save. */
#define CKPT_DECIDE_MIN_UNSAVED ((CKPT_ENERGY + CKPT_RESTORE_ENERGY) / CKPT_POWER)

/* ---------------- Transmission policies (simulation.h) ---------------- */
/* Result table indices: reactive policies, then model and oracle. */
#define TX_ALWAYS           0u           /* every slot                    */
#define TX_STORED           1u           /* slots stored energy alone pays for */
#define TX_HELD             2u           /* last measured power held until the next announcement */
#define TX_MODEL            3u
#define TX_ORACLE           4u
#define N_TX_POLICIES       5u

/* Net slot column titles. */
#define TX_NET_TITLE_A      "net l=" STRINGIFY(TX_NET_LAMBDA_A)
#define TX_PER_TITLE_A      "per net l=" STRINGIFY(TX_NET_LAMBDA_A) " (uJ)"
#define TX_NET_TITLE_B      "net l=" STRINGIFY(TX_NET_LAMBDA_B)
#define TX_PER_TITLE_B      "per net l=" STRINGIFY(TX_NET_LAMBDA_B) " (uJ)"

/* ---------------- Decision costs ---------------- */
#define ENERGY_FILE         ENV_OUT_DIR "measure/tasks_energy.csv"  /* written by measure.py */
#define ENERGY_FIELD_LEN    (ENERGY_FIELD_WIDTH + 1)            /* with terminator */
#define ENERGY_LINE_FORMAT  "%" STRINGIFY(ENERGY_FIELD_WIDTH) "[^,],%f"  /* block,energy_uJ */

/* ---------------- Exports (Gnuplot) ---------------- */
#define DOWNSTREAM_DIR      ENV_OUT_DIR "downstream/"
#define CKPT_INDEX_FILE     DOWNSTREAM_DIR "ckpt_index.csv"
#define CKPT_ENERGY_FILE    DOWNSTREAM_DIR "ckpt_energy.csv"
#define CKPT_EVENTS_FILE    DOWNSTREAM_DIR "ckpt_events.csv"
#define CKPT_SPANS_FILE     DOWNSTREAM_DIR "ckpt_spans.csv"
#define TX_INDEX_FILE       DOWNSTREAM_DIR "tx_index.csv"
#define TX_TRACE_FILE       DOWNSTREAM_DIR "tx_trace.csv"
#define TX_SLOTS_FILE       DOWNSTREAM_DIR "tx_slots.csv"
#define TX_UTILITY_FILE     DOWNSTREAM_DIR "tx_utility.csv"
#define DOWNSTREAM_REPORT_FILE DOWNSTREAM_DIR "report.txt"

#endif /* CONFIG_DOWNSTREAM_H */
