/* ============================================================
 * figures.h - Figures of the task simulation
 *
 * Recorded runs (ckpt_log_t, tx_log_t): the most telling checkpointing windows and transmission announcements are exported to DOWNSTREAM_DIR (one Gnuplot block + one index line per figure) for plot_ckpt.gp and plot_tx.gp; transmission utility goes to tx_utility.csv (plot_utility.gp).
 * ============================================================ */

#ifndef FIGURES_H
#define FIGURES_H

#include <stdint.h>
#include <stdbool.h>

#include "trace.h"
#include "simulation.h"

/* Allocate the recordings for n_test test samples.
 * False out of memory. */
bool task_logs_alloc(ckpt_log_t *ckpt, tx_log_t *tx, uint32_t n_test);

/* Free the recordings. */
void task_logs_free(ckpt_log_t *ckpt, tx_log_t *tx);

/* Select and write the figures of a recorded run. */
bool task_figures_ckpt(const trace_t *tr, uint32_t n_train, const ckpt_log_t *log);
bool task_figures_tx(const trace_t *tr, const tx_log_t *log);

/* Write transmission utility vs lambda over the runs of t (tx_utility.csv). */
bool task_figures_utility(const tx_table_t *t);

#endif /* FIGURES_H */
