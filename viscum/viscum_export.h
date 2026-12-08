/* ============================================================
 * viscum_export.h - Model export as C source (offline only)
 *
 * The model is deployed as const C initialisers, compiled into the firmware and kept in flash (no serialisation format, no loading):
 *  1. viscum_export_model_c writes the model and its n-gram table;
 *  2. viscum_export_definitions writes the library sizes the firmware must be built with (the generated source checks them by #error).
 * ============================================================ */

#ifndef VISCUM_EXPORT_H
#define VISCUM_EXPORT_H

#include <stdio.h>
#include <stdbool.h>

#include "viscum_runtime.h"

/* Write a C source defining `const viscum_model_t <name>`: its n-gram storage (static arrays prefixed by name), floats as exact hexadecimal literals, and #error checks of the library sizes it was built with.
 * include: header declaring the model (e.g. "my_model.h"), or NULL to include viscum_runtime.h only.
 * False on bad arguments or write error. */
bool viscum_export_model_c(FILE *f, const viscum_model_t *model, const char *name, const char *include);

/* Write the compile definitions the firmware needs for this model (VISCUM_MAX_EXEMPLARS, VISCUM_PRED_MAX_SAMPLES), each as prefix NAME=value suffix: e.g. ("-D", " ") for a compiler command line, ("    ", "\n") for a CMake list.
 * False on write error. */
bool viscum_export_definitions(FILE *f, const viscum_model_t *model, const char *prefix, const char *suffix);

#endif /* VISCUM_EXPORT_H */
