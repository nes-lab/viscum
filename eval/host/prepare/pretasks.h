/* ============================================================
 * pretasks.h - Device replay, prepared on the host
 *
 * The device replays the start of the test part.
 * pretasks_run builds the model policy's task decisions (tasks.h) from synthetic states in that replay, for the device to measure their cost (tasks_data.c).
 * ============================================================ */

#ifndef PRETASKS_H
#define PRETASKS_H

#include <stdint.h>
#include <stdbool.h>

#include "config_prepare.h"
#include "trace.h"
#include "tasks.h"
#include "viscum_runtime.h"

/* Samples replayed from n_train: REPLAY_DURATION, within the first test block. */
uint32_t pretasks_replay_samples(const trace_t *tr, uint32_t n_train);

/* Model decisions in one task (trace sample indices). */
typedef struct {
    task_decision_t dec[PRETASK_MAX_DECISIONS];
    uint32_t        n;                      /* decisions, one per synthetic state */
} pretask_t;

typedef struct {
    pretask_t ckpt;
    pretask_t tx;
} pretasks_t;

/* Build the decisions of both tasks.
 * False on a bad task grid, too short test part or failed initialisation. */
bool pretasks_run(const trace_t *tr, uint32_t n_train, const viscum_model_t *model, pretasks_t *out);

#endif /* PRETASKS_H */
