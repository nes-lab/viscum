/* ============================================================
 * report.h - Text report (console + report file) and export files
 * ============================================================ */

#ifndef REPORT_H
#define REPORT_H

#include <stdio.h>
#include <stdint.h>
#include <stdbool.h>

#include "run_stat.h"               /* eval/shared/: statistics over the runs */

/* Create folders dirs[n] (parents first, existing kept).
 * False on error. */
bool  report_mkdirs(const char *const *dirs, uint32_t n);

/* Remove stale regular files of dir (ending with '/') except keep[n] (paths in dir).
 * False if one cannot be removed. */
bool  report_clean(const char *dir, const char *const *keep, uint32_t n);

/* Open an export file and write the printf header line fmt (NULL: none).
 * NULL on error. */
__attribute__((format(printf, 2, 3)))
FILE *report_fopen(const char *path, const char *fmt, ...);

/* Open the report file; false on error. */
bool  report_open(const char *path);

/* Print to the console and, once open, the report file. */
void  report_printf(const char *fmt, ...);

/* Close the report file. */
void  report_close(void);

/* Column of a table of statistics over the runs. */
typedef struct {
    const char *title;
    const char *conv;                       /* printf conversion of the mean, e.g. "%.1f" */
    const char *conv_std;                   /* printf conversion of the deviation */
    int         width;                      /* columns of the cell */
    bool        group_end;                  /* "||" after the cell (end of a group), else "|" */
} report_col_t;

/* Print a table header: group titles (groups: one per group, NULL: none), then the name column `first`, column titles, and an optional text column `tail` (NULL: none). */
void report_table_header(const char *first, const report_col_t *cols, uint32_t n, const char *const *groups, const char *tail);

/* Print a rule across the table. */
void report_table_rule(const report_col_t *cols, uint32_t n);

/* Print a row: name, "mean ± std" per stat (mean alone with < 2 values, "nan" with none), then text tail (NULL: none). */
void report_table_row(const char *name, const report_col_t *cols, const run_stat_t *stats, uint32_t n, const char *tail);

#endif /* REPORT_H */
