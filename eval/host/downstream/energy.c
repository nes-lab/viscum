/* ============================================================
 * energy.c - Device-measured energy of the model task decisions
 * ============================================================ */

#include <stdio.h>
#include <string.h>

#include "config_downstream.h"
#include "energy.h"

bool energy_load(decide_energy_t *en)
{
    *en = (decide_energy_t){ .ckpt = DEFAULT_CKPT_DECIDE_ENERGY, .tx = DEFAULT_TX_DECIDE_ENERGY };

    /* --- Override with ENERGY_FILE --- */
    FILE *f = fopen(ENERGY_FILE, "r");
    if (f == NULL) {
        return true;  /* missing file: keep the defaults */
    }
    const struct { const char *name; float *value; } tasks[] = {
        { "ckpt", &en->ckpt },
        { "tx",   &en->tx },
    };
    bool ok = true;
    char line[ENERGY_LINE_MAX];
    for (uint32_t n = 1u; fgets(line, sizeof(line), f) != NULL; n++) {
        char block[ENERGY_FIELD_LEN];
        float e;
        if (n == 1u || line[0] == '\n') {   /* header, empty lines */
            continue;
        }

        if (sscanf(line, ENERGY_LINE_FORMAT, block, &e) != 2) {
            fprintf(stderr, "%s:%u: malformed line\n", ENERGY_FILE, n);
            ok = false;
            continue;
        }
        for (uint32_t k = 0u; k < ARRAY_LEN(tasks); k++) {
            if (strcmp(block, tasks[k].name) == 0) {
                *tasks[k].value = e;
            }
        }
    }
    fclose(f);
    return ok;
}
