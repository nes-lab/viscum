#!/usr/bin/env python3
"""Parameters tuning of the model for the environment selected for prepare.

Scores grid configurations with prepare --tune (mean pinball loss vs inference cost), writes eval/out/<env>/tune/, then asks which rank to write into the environment header.
Run from the project root:
    python3 eval/host/tune/tune.py [options]      # --help; --apply: previous results
"""

import argparse
import csv
import itertools
import math
import os
import queue
import random
import re
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import environment

BUILD_DIR = "build/tune"
BUILD_TYPE = "MinSizeRel"
CORE_CPUS = "/sys/devices/cpu_core/cpus"   # performance cores of a hybrid processor
RESULTS_FILE = "results.csv"   # under tune_file()
REPORT_FILE = "report.txt"
PLOT_FILE = "pareto.png"
PLOT_SCRIPT = "eval/host/tune/plots/plot_pareto.gp"

# prepare option -> (header #define, is integer: u vs f suffix).
PARAMS = {
    "regimes":    ("N_REGIMES", True),
    "exemplars":  ("N_EXEMPLARS", True),
    "order":      ("HIST_ORDER", True),
    "min-obs":    ("NGRAM_MIN_OBS", True),
    "samples":    ("N_SAMPLES", True),
    "peak-q":     ("PEAK_QUANTILE", False),
    "max-dur":    ("MOTIF_MAX_DUR", False),
    "sigma":      ("PREFIX_SIGMA", False),
    "offset-tau": ("OFFSET_TAU", False),
}

# Default grid (--grid overrides a setting).
# Regimes <= 15 keeps the compact n-gram table (VISCUM_NGRAM_COMPACT_MAX_LABEL).
GRID = {
    "regimes":    [6, 8, 10, 12, 15],
    "exemplars":  [4, 6, 8],
    "order":      [2, 3, 4],
    "min-obs":    [10, 20, 40],
    "samples":    [4, 8, 16],   # Sobol points: powers of 2
    "peak-q":     [0.9, 0.92, 0.935, 0.95],
    "max-dur":    [1.0, 1.3, 1.6],      # <= (RUNTIME_BUF_CAPACITY - 3) * period
    "sigma":      [5.0, 10.0, 20.0],
    "offset-tau": [0.0, 0.1, 0.2, 0.4, 2, 10],   # pull to the mean; 0: pure chaining
}


def tune_file(env, name):
    return os.path.join(environment.out_dir(env, "tune"), name)


def parse_value(name, text):
    return int(text) if PARAMS[name][1] else float(text)


def read_current(path):
    """Return the tuned settings' current values from the header."""
    defines = environment.read_defines(path)
    return {name: parse_value(name, environment.define(defines, macro, path)) for name, (macro, _) in PARAMS.items()}


def parse_grid(overrides):
    grid = dict(GRID)
    for item in overrides:
        name, _, values = item.partition("=")
        if name not in PARAMS or not values:
            sys.exit(f"--grid {item}: expected name=v1,v2,... with name in {', '.join(PARAMS)}")
        grid[name] = [parse_value(name, v) for v in values.split(",")]
    return grid


def configurations(grid, n, seed):
    """Return (all combinations or n sampled without replacement, grid size).
    Samples are decoded from their index, so the grid is never expanded."""
    names = list(grid)
    sizes = [len(grid[k]) for k in names]
    total = math.prod(sizes)
    if n is None or n >= total:
        return [dict(zip(names, values)) for values in itertools.product(*grid.values())], total

    # Draw n indices, decode each one (last setting fastest)
    configs = []
    for index in random.Random(seed).sample(range(total), n):
        config = {}
        for name, size in zip(reversed(names), reversed(sizes)):
            index, k = divmod(index, size)
            config[name] = grid[name][k]
        configs.append({k: config[k] for k in names})
    return configs, total


def build(env):
    """Build the library and prepare in BUILD_DIR; return prepare's path."""
    lib_dir, prep_dir = f"{BUILD_DIR}/viscum", f"{BUILD_DIR}/prepare"
    environment.cmake(environment.VISCUM_SOURCE_DIR, lib_dir, BUILD_TYPE)
    environment.cmake(environment.PREPARE_SOURCE_DIR, prep_dir, BUILD_TYPE, [f"VISCUM_ENV={env}", f"VISCUM_BUILD_DIR={os.path.abspath(lib_dir)}"])
    return f"{prep_dir}/main"


def timing_cores():
    """Return the performance cores of a hybrid CPU, else all available cores."""
    cores = sorted(os.sched_getaffinity(0))

    # CORE_CPUS lists ranges lo-hi
    if os.path.exists(CORE_CPUS):
        with open(CORE_CPUS) as f:
            perf = set()
            for part in f.read().strip().split(","):
                lo, _, hi = part.partition("-")
                perf.update(range(int(lo), int(hi or lo) + 1))
        cores = [c for c in cores if c in perf] or cores
    return cores


def score(exe, config, cores):
    """Return (pl, cost) of a configuration, else the failure reason (last stderr line).
    Runs pinned alone on a core taken from the queue cores."""
    args = [exe, "--tune"] + [f"--{k}={v}" for k, v in config.items()]
    core = cores.get()
    try:
        r = subprocess.run(args, capture_output=True, text=True, preexec_fn=lambda: os.sched_setaffinity(0, {core}))
    finally:
        cores.put(core)

    m = re.search(r"^tune: pl=(\S+) cost=(\S+)$", r.stdout, re.M)
    if r.returncode != 0 or m is None:
        errors = r.stderr.strip().splitlines()
        return errors[-1] if errors else f"exit code {r.returncode}"
    return float(m.group(1)), float(m.group(2))


def pareto(rows):
    """Return indices of the (pl, cost) Pareto front, by increasing cost."""
    # Keep each row better than every cheaper one
    front, best = [], float("inf")
    for i in sorted(range(len(rows)), key=lambda i: (rows[i][1][1], rows[i][1][0])):
        if rows[i][1][0] < best:
            front.append(i)
            best = rows[i][1][0]
    return front


def fmt(v):
    return f"{v:g}"


def fmt_cost(c):
    return f"{c:.2f}us"


def literal(name, value):
    """Return the C literal of a setting value."""
    return f"{value}u" if PARAMS[name][1] else f"{float(value)!r}f"


def write_header(path, config):
    """Write config into the #define lines of path, keeping comment alignment."""
    with open(path) as f:
        text = f.read()
    for name, value in config.items():
        macro = PARAMS[name][0]
        lit = literal(name, value)
        m = re.compile(rf"^(#define\s+{macro}\s+)(\S+)( *)", re.M).search(text)   # prefix, value, padding
        # Pad to the old width (at least one space before a comment)
        width = len(m.group(2)) + len(m.group(3))
        pad = " " * max(width - len(lit), 1 if m.group(3) else 0)
        text = text[:m.start()] + m.group(1) + lit + pad + text[m.end():]
    with open(path, "w") as f:
        f.write(text)


def plot(env):
    """Plot the front to PLOT_FILE; only warn if Gnuplot fails or is missing."""
    plot_file = tune_file(env, PLOT_FILE)
    variables = f"results='{tune_file(env, RESULTS_FILE)}'; output='{plot_file}'; env='{env}'"
    try:
        r = subprocess.run(["gnuplot", "-e", variables, PLOT_SCRIPT], capture_output=True, text=True)
    except FileNotFoundError:
        print("no plot: gnuplot not found")
        return
    if r.returncode != 0:
        print(f"no plot: gnuplot failed\n{r.stderr}")
    else:
        print(f"front plotted in {plot_file}")


def ask_apply(rows, header):
    """Ask a rank to write into header (empty: none); return the config written or None."""
    rank = environment.ask(f"\nrank to write into {header} (1-{len(rows)}, empty: none): ",
                           lambda a: int(a) if a.isdigit() and 1 <= int(a) <= len(rows) else None, "rank")
    if rank is None:
        print("no configuration written")
        return None

    config, s = rows[rank - 1]
    write_header(header, config)
    print(f"rank {rank} (pl {s[0]:.6g}, cost {fmt_cost(s[1])}) "
          f"written to {header}: rebuild prepare")
    return config


def read_results(path):
    """Return the rows (config, (pl, cost)) of a results file, by rank."""
    rows = []
    with open(path, newline="") as f:
        for r in sorted(csv.DictReader(f), key=lambda r: int(r["rank"])):
            config = {k: parse_value(k, r[k]) for k in PARAMS}
            pl = r["pl"] if "pl" in r else r["pl_value"]   # legacy column name
            rows.append((config, (float(pl), float(r["cost"]))))
    return rows


def apply_previous(env, header):
    """--apply: redo the report of the previous tuning against the header's current configuration and ask a rank to write, without scoring."""
    results_file, report_file = tune_file(env, RESULTS_FILE), tune_file(env, REPORT_FILE)
    if not os.path.exists(results_file):
        sys.exit(f"no previous tuning of {env}: no {results_file}")
    rows = read_results(results_file)

    # Summary lines of the old report: from line 2 to the first blank line
    summary = [f"{len(rows)} configurations scored (previous tuning)"]
    if os.path.exists(report_file):
        with open(report_file) as f:
            previous = f.read().splitlines()
        if "" in previous:
            summary = previous[1:previous.index("")]

    report_and_apply(env, header, rows, read_current(header), summary)


def config_columns(config, names):
    return " ".join(f"{fmt(config[k]):>10}" for k in names)


def write_results(env, header, rows, current, summary, quiet=False):
    """Write RESULTS_FILE (ranked by pl), REPORT_FILE (summary, Pareto front, current configuration; also printed unless quiet) and the plot.
    Return the rows by rank."""
    # --- Rank by pl, find the Pareto front ---
    rows.sort(key=lambda r: r[1][0])
    front = pareto(rows)
    on_front = set(front)

    # --- Write the results ---
    results_file, report_file = tune_file(env, RESULTS_FILE), tune_file(env, REPORT_FILE)
    os.makedirs(environment.out_dir(env, "tune"), exist_ok=True)
    names = list(PARAMS)
    with open(results_file, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rank"] + names + ["pl", "cost", "pareto", "current"])
        for i, (config, s) in enumerate(rows):
            w.writerow([i + 1] + [fmt(config[k]) for k in names] + [f"{s[0]:.6g}", f"{s[1]:.4g}", int(i in on_front), int(config == current)])

    # --- Report: Pareto front, then current configuration ---
    # The current configuration is the reference of the comparisons
    i_cur = next((i for i, (c, _) in enumerate(rows) if c == current), None)
    ref = rows[i_cur][1] if i_cur is not None else None

    # Title, summary, front table header
    lines = [f"environment {env} ({header}), pl (normalised, mean over the horizons, "
             f"validation run) vs cost (CPU time per prediction): lower is better"] + summary
    lines += ["", f"Pareto front ({len(front)} configurations, by increasing cost; "
                  "vs current: mean pinball loss change, cost ratio):",
              " rank | " + " ".join(f"{k:>10}" for k in names) + f" | {'pl':>10}       cost |  vs current"]

    # One line per front configuration, vs current
    for i in front:
        config, s = rows[i]
        versus = "" if ref is None else f" | {100.0 * (s[0] - ref[0]) / ref[0]:+6.1f} % x{s[1] / ref[1]:.2f}"
        mark = "  (current)" if i == i_cur else ""
        lines.append(f" {i + 1:4} | {config_columns(config, names)} | {s[0]:10.6g} {fmt_cost(s[1]):>10}"
                     f"{versus}{mark}")

    # Current configuration: rank, pl, cost, position to the front
    lines.append("")
    if ref is None:
        lines.append("current configuration: not scored (failed, or changed since)")
    else:
        dominated = sum(1 for _, s in rows if s[0] <= ref[0] and s[1] <= ref[1] and s != ref)
        where = "on the front" if i_cur in on_front else f"dominated by {dominated} configurations"
        lines.append(f"current configuration: rank {i_cur + 1}, pl {ref[0]:.6g}, "
                     f"cost {fmt_cost(ref[1])}, {where}")
        lines.append(f"  {config_columns(current, names)}")

    with open(report_file, "w") as f:
        f.write("\n".join(lines) + "\n")
    if not quiet:
        print("\n".join(lines))
        print(f"\nwritten to {results_file} and {report_file}")
    plot(env)
    return rows


def report_and_apply(env, header, rows, current, summary):
    """Write the results, ask a rank to apply, then rewrite them with it as current."""
    rows = write_results(env, header, rows, current, summary)
    applied = ask_apply(rows, header)
    if applied is not None:
        write_results(env, header, rows, applied, summary, quiet=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--configs", type=int, default=None,
                    help="configurations scored, drawn at random from the grid (default: all)")
    ap.add_argument("--seed", type=int, default=0, help="seed of the draw (default: 0)")
    ap.add_argument("--jobs", type=int, default=None,
                    help="parallel runs, one core each (default and at most: the performance cores)")
    ap.add_argument("--grid", action="append", default=[], metavar="NAME=V1,V2,...",
                    help=f"values of one setting ({', '.join(PARAMS)}), repeatable")
    ap.add_argument("--apply", action="store_true",
                    help="no tuning: report of the previous one, then the rank to write")
    a = ap.parse_args()

    env = environment.selected_env()
    header = environment.env_header(env)
    if not os.path.exists(header):
        sys.exit(f"unknown environment {env}: no {header}")

    if a.apply:
        apply_previous(env, header)
        return

    if a.configs is not None and a.configs < 1:
        sys.exit("--configs must be at least 1")

    # Draw configurations; add the current one as reference
    current = read_current(header)
    grid = parse_grid(a.grid)
    configs, total = configurations(grid, a.configs, a.seed)
    extra = current not in configs
    if extra:
        configs.append(current)

    # Build; one job per timing core
    exe = build(env)
    core_list = timing_cores()
    jobs = len(core_list) if a.jobs is None else max(1, min(a.jobs, len(core_list)))
    cores = queue.Queue()
    for c in core_list[:jobs]:
        cores.put(c)
    print(f"tune {env}: {len(configs)} configurations ({total} in the grid"
          f"{', plus the current one' if extra else ''}), {jobs} jobs on cores "
          f"{','.join(map(str, core_list[:jobs]))}", flush=True)

    # Score in parallel, printing progress with the best score so far
    rows, failures, best = [], Counter(), None
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for k, (config, s) in enumerate(zip(configs, pool.map(lambda c: score(exe, c, cores), configs)), 1):
            if isinstance(s, str):
                failures[s] += 1
            else:
                rows.append((config, s))
                best = s if best is None or s[0] < best[0] else best
            if k % 50 == 0 or k == len(configs):
                found = (f", best pl {best[0]:.6g} (cost {fmt_cost(best[1])})"
                         if best is not None else ", no configuration scored yet")
                print(f"  {k}/{len(configs)}{found}", flush=True)

    # Report, ask which rank to write
    if not rows:
        sys.exit("every configuration failed:\n" + "\n".join(f"  {n} x {r}" for r, n in failures.most_common()))
    summary = [f"{len(rows)} configurations scored, {sum(failures.values())} failed "
               f"({total} in the grid, seed {a.seed})"]
    summary += [f"  failed: {n} x {reason}" for reason, n in failures.most_common()]
    report_and_apply(env, header, rows, current, summary)


if __name__ == "__main__":
    main()
