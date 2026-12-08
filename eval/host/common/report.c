/* ============================================================
 * report.c - Text report and export files
 * ============================================================ */

#define _POSIX_C_SOURCE 200809L     /* mkdir, dirfd, fstatat, unlinkat */

#include <stdarg.h>
#include <string.h>
#include <math.h>
#include <errno.h>
#include <dirent.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>

#include "config_host.h"
#include "report.h"

_Static_assert(REPORT_NAME_WIDTH + 2 < REPORT_CELL_MAX, "REPORT_NAME_WIDTH + 2 < REPORT_CELL_MAX: the rule of the name column (config_host.h)");

static FILE *report_file = NULL;

bool report_mkdirs(const char *const *dirs, uint32_t n)
{
    for (uint32_t k = 0u; k < n; k++) {
        if (mkdir(dirs[k], 0777) != 0 && errno != EEXIST) {
            fprintf(stderr, "cannot create %s\n", dirs[k]);
            return false;
        }
    }
    return true;
}

/* True if name is the basename of one of keep[n]. */
static bool report_kept(const char *name, const char *const *keep, uint32_t n)
{
    for (uint32_t k = 0u; k < n; k++) {
        const char *slash = strrchr(keep[k], '/');
        if (strcmp(name, (slash != NULL) ? slash + 1 : keep[k]) == 0) {
            return true;
        }
    }
    return false;
}

bool report_clean(const char *dir, const char *const *keep, uint32_t n)
{
    DIR *d = opendir(dir);
    if (d == NULL) {
        fprintf(stderr, "cannot open %s\n", dir);
        return false;
    }
    bool ok = true;
    for (struct dirent *e = readdir(d); e != NULL; e = readdir(d)) {
        struct stat st;
        if (report_kept(e->d_name, keep, n) || fstatat(dirfd(d), e->d_name, &st, AT_SYMLINK_NOFOLLOW) != 0 || !S_ISREG(st.st_mode)) {
            continue;  /* kept, or not a regular file */
        }
        if (unlinkat(dirfd(d), e->d_name, 0) != 0) {
            fprintf(stderr, "cannot remove %s%s\n", dir, e->d_name);
            ok = false;
        }
    }
    closedir(d);
    return ok;
}

FILE *report_fopen(const char *path, const char *fmt, ...)
{
    FILE *f = fopen(path, "w");
    if (f == NULL) {
        fprintf(stderr, "cannot open %s\n", path);
        return NULL;
    }
    if (fmt != NULL) {
        va_list args;
        va_start(args, fmt);
        vfprintf(f, fmt, args);
        va_end(args);
        fputc('\n', f);
    }
    return f;
}

bool report_open(const char *path)
{
    report_file = fopen(path, "w");
    if (report_file == NULL) {
        fprintf(stderr, "cannot open %s\n", path);
        return false;
    }
    return true;
}

void report_printf(const char *fmt, ...)
{
    va_list args;
    va_start(args, fmt);

    /* va_copy: the arguments are consumed twice */
    if (report_file != NULL) {
        va_list copy;
        va_copy(copy, args);
        vfprintf(report_file, fmt, copy);
        va_end(copy);
    }

    vprintf(fmt, args);
    va_end(args);
}

void report_close(void)
{
    if (report_file != NULL) {
        fclose(report_file);
        report_file = NULL;
    }
}

/* Separator before column k: doubled after a group end; rule: '+' instead of '|'. */
static const char *report_sep(const report_col_t *cols, uint32_t k, bool rule)
{
    bool group = k > 0u && cols[k - 1u].group_end;
    return rule ? (group ? "++" : "+") : (group ? "||" : "|");
}

void report_table_header(const char *first, const report_col_t *cols, uint32_t n, const char *const *groups, const char *tail)
{
    /* --- Group titles, each spanning its columns --- */
    if (groups != NULL) {
        report_printf("%*s", REPORT_NAME_WIDTH + 2, "");
        uint32_t g = 0u, first_k = 0u;
        int width = 0;
        for (uint32_t k = 0u; k < n; k++) {
            width += cols[k].width + 2 + ((k > first_k) ? 1 : 0);   /* cell + 2 spaces + inner "|" */
            if (cols[k].group_end || k + 1u == n) {
                report_printf("%s %-*s", report_sep(cols, first_k, false), width - 1, groups[g++]);
                width = 0;
                first_k = k + 1u;
            }
        }
        report_printf("\n");
    }

    /* --- Column titles --- */
    report_printf(" %-*s ", REPORT_NAME_WIDTH, first);
    for (uint32_t k = 0u; k < n; k++) {
        report_printf("%s %*s ", report_sep(cols, k, false), cols[k].width, cols[k].title);
    }
    report_printf((tail != NULL) ? "%s %s\n" : "\n", report_sep(cols, n, false), tail);
}

void report_table_rule(const report_col_t *cols, uint32_t n)
{
    char dashes[REPORT_CELL_MAX];
    (void)memset(dashes, '-', sizeof(dashes) - 1u);
    dashes[sizeof(dashes) - 1u] = '\0';
    report_printf("%.*s", REPORT_NAME_WIDTH + 2, dashes);
    for (uint32_t k = 0u; k < n; k++) {
        report_printf("%s%.*s", report_sep(cols, k, true), cols[k].width + 2, dashes);
    }
    report_printf("\n");
}

void report_table_row(const char *name, const report_col_t *cols, const run_stat_t *stats, uint32_t n, const char *tail)
{
    report_printf(" %-*s ", REPORT_NAME_WIDTH, name);
    for (uint32_t k = 0u; k < n; k++) {
        /* "±" is two bytes but one column: pad one more */
        char mean[REPORT_CELL_MAX], std[REPORT_CELL_MAX], cell[3u * REPORT_CELL_MAX];
        int pad = cols[k].width;
        (void)snprintf(mean, sizeof(mean), cols[k].conv, run_stat_mean(&stats[k]));
        if (stats[k].n >= 2u) {
            (void)snprintf(std, sizeof(std), cols[k].conv_std, run_stat_std(&stats[k]));
            (void)snprintf(cell, sizeof(cell), "%s ± %s", mean, std);
            pad++;
        } else {
            (void)snprintf(cell, sizeof(cell), "%s", mean);
        }
        report_printf("%s %*s ", report_sep(cols, k, false), pad, cell);
    }
    report_printf((tail != NULL) ? "%s %s\n" : "\n", report_sep(cols, n, false), tail);
}
