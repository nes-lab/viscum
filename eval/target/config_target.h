/* ============================================================
 * config_target.h - Device application settings (shared ones:
 * eval/shared/config_shared.h)
 *  1. Settings: free choices.
 *  2. Fixed constants: hardware, energy marker codes (this file is parsed by eval/host/measure/measure.py).
 * ============================================================ */

#ifndef CONFIG_TARGET_H
#define CONFIG_TARGET_H

#include <stdint.h>

#include "config_shared.h"          /* eval/shared/: runtime, metrics, horizons, baselines */

/* ============================================================
 * 1. SETTINGS
 * ============================================================ */

/* ---------------- Replay ---------------- */
#define REPLAY_PERIOD       1.0f         /* one prediction every (s)      */

/* ---------------- Measures ---------------- */
#define UNIT_LEVEL          0.5f         /* quantile level of the timed unit prediction */

/* ---------------- Console ---------------- */
#define CONSOLE_CELL_MAX    32u          /* characters of a number of a console table, at most */
#define CONSOLE_LABEL_WIDTH 22u          /* label column of the time and RAM tables */

/* ---------------- Energy markers ---------------- */
/* GPIOs recorded by the Power Profiler Kit II digital inputs: a window, high during each timed prediction or decision, and its code, set before the window rises.
 * Free DK pins (Arduino D2-D7, P1.03-P1.08); the code bits follow the window pin on the same port. */
#define MARK_GPIO_PORT      1u           /* P1                            */
#define MARK_PIN_WINDOW     3u           /* P1.03 -> PPK2 D0              */
#define MARK_PIN_CODE       4u           /* P1.04.. -> PPK2 D1..: method bits, then block bits */
#define MARK_METHOD_BITS    3u           /* method index (config_shared.h): 0 model, then the baselines */
#define MARK_METHOD_RUN     7u           /* method code of the start of a run (block MARK_BLOCK_MULTI): above every method */
#define MARK_RUN_US         200u         /* window of the start of a run (us): several PPK2 samples */

/* ---------------- Supply voltage ---------------- */
/* SAADC on the internal VDD input, read once before the replay (for the energy).
 * Gain 1/6, 0.6 V reference: 3.6 V full scale. */
#define VDD_ADC_CHANNEL     0u
#define VDD_ADC_GAIN        ADC_GAIN_1_6
#define VDD_ADC_RESOLUTION  12u          /* bits                          */
#define VDD_ADC_OVERSAMPLING 8u          /* 2^8 conversions averaged      */
#define VDD_ADC_ACQ_US      10u          /* acquisition time (us)         */

/* ============================================================
 * 2. FIXED CONSTANTS
 * ============================================================ */

/* ---------------- Measures ---------------- */
#define STACK_PAINT         0xAAAAAAAAu  /* pattern of the free stack (stack peak) */

/* ---------------- Energy markers ---------------- */
#define MARK_PORT_PINS      32u          /* pins of a GPIO port           */

/* Block part of a marker code (decoded from the PPK2 capture). */
#define MARK_BLOCK_MULTI    0u           /* every horizon and level at once */
#define MARK_BLOCK_UNIT     1u           /* one horizon, one level        */
#define MARK_BLOCK_CKPT     2u           /* checkpointing decision (tasks.h) */
#define MARK_BLOCK_TX       3u           /* transmission decision (tasks.h) */
#define MARK_BLOCK_BITS     2u
#define MARK_CODE_BITS      (MARK_METHOD_BITS + MARK_BLOCK_BITS)
#define MARK_CODE_MASK      (((1u << MARK_CODE_BITS) - 1u) << MARK_PIN_CODE)   /* code pins on the port */
#define MARK_CODE(method, block) ((uint32_t)(method) | ((uint32_t)(block) << MARK_METHOD_BITS))

#endif /* CONFIG_TARGET_H */
