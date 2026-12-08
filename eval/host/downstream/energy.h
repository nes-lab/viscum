/* ============================================================
 * energy.h - Device-measured energy of the model task decisions
 *
 * ENERGY_FILE (from measure.py): header, then "block,energy_uJ,energy_std_uJ" per task (block: ckpt or tx; std not read).
 * Missing file or line keeps DEFAULT_*_DECIDE_ENERGY.
 * ============================================================ */

#ifndef ENERGY_H
#define ENERGY_H

#include <stdint.h>
#include <stdbool.h>

typedef struct {
    float ckpt;                             /* uJ per decision            */
    float tx;
} decide_energy_t;

/* Load decision costs (defaults, then ENERGY_FILE).
 * False on a malformed line (values still set). */
bool energy_load(decide_energy_t *en);

#endif /* ENERGY_H */
