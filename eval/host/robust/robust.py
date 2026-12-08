#!/usr/bin/env python3
"""Robustness sweeps: every method trained in the conditions of the protocol (training as recorded, 100 Hz), then evaluated with a perturbed test part; ground truth stays the recorded trace.

Sweeps (prepare --robust, one setting changed at a time, see trace.h):
  sample-rate       share F of test samples read (one in 1/F); predictors keep their period, the model gets the read instants
  jitter            relative std of the test sampling intervals
  outage-share      share of samples lost, outages of OUTAGE_DURATION s on average (the protocol itself has no outage)
Writes eval/out/<env>/robust/results.csv (whitespace-separated, '#' header: sweep value method lost, then scores and their std) and report.txt for the selected environment.
Builds into build/robust/ (Release).
Run from the project root:
    python3 eval/host/robust/robust.py [--sweep NAME ...] [--jobs N]
"""

import argparse
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import environment  # noqa: E402

BUILD_DIR = "build/robust"
BUILD_TYPE = "Release"
RESULTS_FILE = "results.csv"   # robust folder
REPORT_FILE = "report.txt"

# ---------------- Settings ----------------
OUTAGE_DURATION = 0.5     # mean outage along the outage-share sweep (s)
SWEEPS = {
    "sample-rate":     [0.02, 0.04, 0.1, 0.2, 0.5, 1.0],         # 2-100 Hz; 1/F divides the 50 samples between evaluations
    "jitter":          [0.0, 0.05, 0.1, 0.2, 0.3, 0.5],          # <= SAMPLING_JITTER_MAX
    "outage-share":    [0.0, 0.05, 0.1, 0.25, 0.5],
}
NOMINAL = {"sample-rate": 1.0, "jitter": 0.0, "outage-share": 0.0}   # protocol point

COLUMNS = ["pl", "skill", "vs", "vs_skill", "cover", "sharp"]   # each also has a _std


def outage_args(share):
    """Return outage options losing share of samples, mean outage OUTAGE_DURATION s."""
    return [f"--outage-share={share:.8g}", f"--outage-duration={OUTAGE_DURATION:.8g}"]


def sweep_args(sweep, value):
    """Return prepare --robust options for a sweep point (none at nominal)."""
    if value == NOMINAL[sweep]:
        return []
    if sweep == "sample-rate":
        return [f"--sample-rate={value:g}"]
    if sweep == "jitter":
        return [f"--jitter={value:g}"]
    if sweep == "outage-share":
        return outage_args(value)
    raise ValueError(sweep)


def build(envs):
    """Build the library once and prepare per environment; return {env: prepare path}."""
    lib_dir = f"{BUILD_DIR}/viscum"
    environment.cmake(environment.VISCUM_SOURCE_DIR, lib_dir, BUILD_TYPE)
    exes = {}
    for env in envs:
        prep_dir = f"{BUILD_DIR}/{env}"
        environment.cmake(environment.PREPARE_SOURCE_DIR, prep_dir, BUILD_TYPE,
                          [f"VISCUM_ENV={env}", f"VISCUM_BUILD_DIR={os.path.abspath(lib_dir)}"])
        exes[env] = f"{prep_dir}/main"
    return exes


def run(exe, args):
    """Run prepare --robust; return (lost share, {method: {column: value}}), else the failure reason."""
    r = subprocess.run([exe, "--robust", *args], capture_output=True, text=True)
    lost = re.search(r"^robust: env=\S+ samples=\d+ lost=(\S+)$", r.stdout, re.M)
    methods = {}
    for m in re.finditer(r"^robust: method=(\S+) (.*)$", r.stdout, re.M):
        methods[m.group(1)] = {k: float(v) for k, v in (kv.split("=") for kv in m.group(2).split())}
    if r.returncode != 0 or lost is None or not methods:
        errors = r.stderr.strip().splitlines()
        return errors[-1] if errors else f"exit code {r.returncode}"
    return float(lost.group(1)), methods


def write_results(env, sweeps, points, scores):
    """Write RESULTS_FILE (one line per sweep, value, method) and REPORT_FILE; return the RESULTS_FILE path."""
    folder = environment.out_dir(env, "robust")
    os.makedirs(folder, exist_ok=True)
    header = "# sweep value method lost " + " ".join(f"{c} {c}_std" for c in COLUMNS)
    lines, report = [header], []
    for sweep in sweeps:
        report += ["", f"{sweep}", f"  {'value':>8} {'lost %':>7}  {'method':<12} {'PL skill %':>16} {'VS skill %':>16}"]
        for value in SWEEPS[sweep]:
            s = scores[points[(sweep, value)]]
            if isinstance(s, str):
                report.append(f"  {value:8.4g} failed: {s}")
                continue
            lost, methods = s
            for k, (name, cols) in enumerate(methods.items()):
                lines.append(f"{sweep} {value:.6g} {name} {lost:.6g} " + " ".join(f"{cols[c]:.6g} {cols[c + '_std']:.6g}" for c in COLUMNS))
                report.append(f"  {(f'{value:8.4g}' if k == 0 else ''):>8} {(f'{100 * lost:7.1f}' if k == 0 else ''):>7}  {name:<12} "
                              f"{cols['skill']:7.1f} ± {cols['skill_std']:5.1f} {cols['vs_skill']:7.1f} ± {cols['vs_skill_std']:5.1f}")
    path = os.path.join(folder, RESULTS_FILE)
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(folder, REPORT_FILE), "w") as f:
        f.write(f"robustness of {env}: trained as recorded, test part perturbed, one setting at a time; skills over persistence, mean ± std over the runs\n")
        f.write("\n".join(report) + "\n")
    print(f"{env}:" + "\n".join(report))
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sweep", nargs="+", choices=list(SWEEPS), help="sweeps (default: all)")
    parser.add_argument("--jobs", type=int, default=os.cpu_count(), help="runs in parallel (default: every core)")
    args = parser.parse_args()
    envs = [environment.selected_env()]
    sweeps = args.sweep or list(SWEEPS)

    # --- Build, list distinct runs (sweeps share the nominal point) ---
    exes = build(envs)
    runs, points = [], {}       # runs: (env, args); points: (env, sweep, value) -> run index
    for env in envs:
        for sweep in sweeps:
            for value in SWEEPS[sweep]:
                key = (env, tuple(sweep_args(sweep, value)))
                if key not in runs:
                    runs.append(key)
                points[(env, sweep, value)] = runs.index(key)
    print(f"{len(runs)} runs of prepare --robust on {args.jobs} cores")

    # --- Run in parallel ---
    def job(k):
        env, a = runs[k]
        s = run(exes[env], list(a))
        print(f"  [{k + 1}/{len(runs)}] {env} {' '.join(a) or '(nominal)'}: {'failed: ' + s if isinstance(s, str) else 'done'}", flush=True)
        return s
    with ThreadPoolExecutor(max_workers=max(args.jobs, 1)) as pool:
        scores = list(pool.map(job, range(len(runs))))

    # --- Write results ---
    for env in envs:
        env_points = {(sw, v): points[(env, sw, v)] for sw in sweeps for v in SWEEPS[sw]}
        path = write_results(env, sweeps, env_points, scores)
        print(f"results in {path}")
    if any(isinstance(s, str) for s in scores):
        sys.exit("some runs failed")


if __name__ == "__main__":
    main()
