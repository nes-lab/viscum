#!/usr/bin/env python3
"""Energy of device predictions and task decisions, from a Power Profiler Kit II capture (with the device's GPIO markers) and the console of the same run (eval/out/<env>/deploy/report.txt).
The device replays the trace DEFAULT_RUNS times, marking each run start; energy is computed per run, then reported as mean ± std.
Writes eval/out/<env>/measure/report.txt and tasks_energy.csv (block,energy_uJ,energy_std_uJ).
Run from the project root after deploy/run.py (no capture: pick a CSV from eval/out/<env>/deploy; vdd_V overrides the device reading):
    python3 eval/host/measure/measure.py [capture.csv [vdd_V]]
"""

import csv
import glob
import os
import re
import statistics
import sys
from collections import deque

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import environment  # noqa: E402

CONSOLE_FILE = "report.txt"             # deploy folder (run.py)
OUT_FILE = "report.txt"                 # measure folder
DATA_FILE = "tasks_energy.csv"          # measure folder, read by downstream/energy.c
VDD = 3.0           # V, fallback supply (DK default)
REST_MS = 200.0     # ms at capture end used for the rest current
TASK_BLOCKS = ("ckpt", "tx")    # task-decision blocks (model only)

CH_WINDOW = 0       # window channel (D0); the code follows on the next ones


def read_marks():
    """Return (method bits, block bits, {code: block name}, run-start code) from the MARK_* defines of CONFIG_TARGET."""
    path = environment.CONFIG_TARGET
    defines = environment.read_defines(path)

    def mark(name):
        return int(environment.define(defines, name, path), 0)

    method_bits, block_bits = mark("MARK_METHOD_BITS"), mark("MARK_BLOCK_BITS")
    run_code = mark("MARK_METHOD_RUN") | (mark("MARK_BLOCK_MULTI") << method_bits)
    blocks = {int(v, 0): k[len("MARK_BLOCK_"):].lower() for k, v in defines.items()
              if k.startswith("MARK_BLOCK_") and k != "MARK_BLOCK_BITS"}
    return method_bits, block_bits, blocks, run_code


def read_console(path):
    """Parse the console.
    Return ({block: [method names]} from the cost tables, task blocks present, runs as [{code: (mean time us, count)}], device supply in V or None)."""
    names, tasks, runs, block = {}, set(), [], None
    vdd = None
    with open(path) as f:
        for line in f:
            m = re.match(r"target: vdd (\d+) mV", line)
            if m and int(m.group(1)) > 0:
                vdd = int(m.group(1)) * 1e-3

            # "target: run": code:ns:count per marked code
            m = re.match(r"target: run (\d+)((?: \d+:\d+:\d+)*)\s*$", line)
            if m:
                codes = {}
                for token in m.group(2).split():
                    code, ns, count = (int(x) for x in token.split(":"))
                    codes[code] = (ns * 1e-3, count)
                runs.append(codes)
                continue

            # Title line of a prediction block
            m = re.match(r" (unit|multi) \(", line)
            if m:
                block = m.group(1)
                names[block] = []
                continue

            # Cost row: name | time | RAM | RAM | count (headers have no number)
            cols = line.split("|")
            if line.startswith("target:") or len(cols) != 5 or not re.match(r"\s*(nan|[\d.])", cols[1]):
                continue
            name = cols[0].strip()
            if name in TASK_BLOCKS:
                tasks.add(name)
                block = None
            elif block is not None:
                names[block].append(name)
    if not runs:
        sys.exit(f"no run in {path}: run run.py first")
    return names, tasks, runs, vdd


def read_capture(path):
    """Yield PPK2 rows: time (ms), current (uA), digital bits as a string (D0 first).
    Channels come as one "D0-D7" column or one column each."""
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        i_t = next(i for i, h in enumerate(header) if h.lower().startswith("timestamp"))
        i_i = next(i for i, h in enumerate(header) if h.lower().startswith("current"))
        i_d = [i for i, h in enumerate(header) if re.fullmatch(r"D\d(-D\d)?", h)]
        if not i_d:
            sys.exit(f"no digital channels in {path}: enable them in the Power Profiler")

        for row in reader:
            if len(row) <= max(i_d):
                continue
            yield float(row[i_t]), float(row[i_i]), "".join(row[i].strip() for i in i_d)


def ask_capture(env):
    """Ask for a capture among the deploy folder CSVs; None if cancelled."""
    folder = environment.out_dir(env, "deploy")
    captures = sorted(os.path.basename(p) for p in glob.glob(f"{folder}/*.csv"))
    if not captures:
        sys.exit(f"no capture in {folder}: export the PPK2 capture there, or give its path")
    name = environment.ask_choice(captures, "capture", "cancel")
    return os.path.join(folder, name) if name is not None else None


def mean_std(values):
    """Return mean and sample std (0 for a single value)."""
    return statistics.fmean(values), (statistics.stdev(values) if len(values) > 1 else 0.0)


def fmt(values, conv, width):
    """Return "mean ± std" right-aligned in width (mean alone for one value)."""
    m, s = mean_std(values)
    text = f"{m:{conv}} ± {s:{conv}}" if len(values) > 1 else f"{m:{conv}}"
    return f"{text:>{width}}"


def main():
    # --- Markers, capture, console, supply voltage ---
    env = environment.export_env()
    method_bits, block_bits, blocks, run_code = read_marks()
    capture = sys.argv[1] if len(sys.argv) > 1 else ask_capture(env)
    if capture is None:
        sys.exit("no capture chosen")
    names, tasks, runs, vdd_device = read_console(os.path.join(environment.out_dir(env, "deploy"), CONSOLE_FILE))
    if len(sys.argv) > 2:
        vdd, vdd_src = float(sys.argv[2]), "argument"
    elif vdd_device is not None:
        vdd, vdd_src = vdd_device, "device SAADC"
    else:
        vdd, vdd_src = VDD, "default, no device reading"

    # --- Accumulate current while D0 is high, per (run, code); keep the tail for the rest current ---
    acc = {}            # (run, code): [current sum, samples]
    t_first = t_last = None
    n_rows = 0
    run, in_marker = -1, False
    tail = deque()
    for t, i, bits in read_capture(capture):
        t_first = t if t_first is None else t_first
        t_last = t
        n_rows += 1
        tail.append((t, i))     # last REST_MS
        while tail[0][0] < t - REST_MS:
            tail.popleft()
        if bits[CH_WINDOW] != "1":
            in_marker = False
            continue
        code = int(bits[CH_WINDOW + 1:CH_WINDOW + 1 + method_bits + block_bits][::-1], 2)   # LSB first
        if code == run_code:
            run += 0 if in_marker else 1
            in_marker = True
            continue
        in_marker = False
        s = acc.setdefault((run, code), [0.0, 0])
        s[0] += i
        s[1] += 1
    if n_rows < 2 or not acc:
        sys.exit(f"no marked prediction in {capture} (D0 never high: wiring, channels)")
    if run + 1 != len(runs):
        sys.exit(f"{run + 1} run markers in {capture}, {len(runs)} runs in the console: capture the whole replay of the same run")

    # Sampling period, rest current
    dt_us = (t_last - t_first) * 1e3 / (n_rows - 1)
    i_rest = sum(i for _, i in tail) / len(tail)

    # --- Energy per prediction/decision per block and method, mean ± std over runs ---
    lines = [f"capture: {capture}, {n_rows} samples, {dt_us:.1f} us apart, {(t_last - t_first) / 1e3:.2f} s, {len(runs)} runs",
             f"supply: {vdd:.3f} V ({vdd_src}), rest current (last {REST_MS:.0f} ms): {i_rest:.1f} uA",
             "energy of one prediction or decision in a run = supply x mean current while marked x mean time (console of the run);",
             "mean ± std over the runs. covered: marked time seen by the PPK2 / time of the predictions (DWT): near 100 % if wired right."]
    header = (f"| {'samples':>8} {'covered (%)':>11} | {'current (uA)':>17} {'power (mW)':>10} | {'time (us)':>15}"
              f" | {'energy (uJ)':>17} {'net (uJ)':>17}")

    def energy_line(label, code):
        """Append the report line of a code; return its per-run net energies (uJ), None if unmarked."""
        # energy = vdd x mean marked current x console time; net subtracts the rest current
        current, covered, time_us, energy, net, n_total = [], [], [], [], [], 0
        for r, codes in enumerate(runs):
            s, n = acc.get((r, code), (0.0, 0))
            if code not in codes or n == 0:
                continue
            t_us, count = codes[code]
            i_mean = s / n
            n_total += n
            current.append(i_mean)
            covered.append(100.0 * n * dt_us / (count * t_us) if count * t_us > 0 else float("nan"))
            time_us.append(t_us)
            energy.append(vdd * i_mean * t_us * 1e-6)
            net.append(vdd * (i_mean - i_rest) * t_us * 1e-6)
        if not current:
            lines.append(f"{label} | {0:8} {'-':>11} | (no marked sample)")
            return None
        lines.append(f"{label} | {n_total:8} {statistics.fmean(covered):11.1f} | {fmt(current, '.1f', 17)} {vdd * statistics.fmean(current) * 1e-3:10.2f}"
                     f" | {fmt(time_us, '.1f', 15)} | {fmt(energy, '.3f', 17)} {fmt(net, '.3f', 17)}")
        return net

    # Prediction blocks: one line per method
    pred_blocks = [(c, b) for c, b in blocks.items() if b in names]
    if pred_blocks:
        lines += ["", f"{' prediction  method':<23}{header}"]
    for code_block, block in pred_blocks:
        lines.append(f" {block}")
        for method, name in enumerate(names[block]):
            energy_line(f"{'':10}{name:<12}", method | (code_block << method_bits))

    # Task blocks: model decision only (method 0), separate table
    task_blocks = [(c, b) for c, b in blocks.items() if b in tasks]
    if task_blocks:
        lines += ["", f"{' decision':<23}{header}"]
    task_energy = {}    # block: per-run net energies (uJ)
    for code_block, block in task_blocks:
        e = energy_line(f" {block:<9}{'':12}", code_block << method_bits)
        if e is not None:
            task_energy[block] = e

    # Marked codes matching no block/method
    known = {m | (c << method_bits) for c, b in pred_blocks for m in range(len(names[b]))}
    known |= {c << method_bits for c, _ in task_blocks}
    unknown = sorted({code for _, code in acc} - known)
    if unknown:
        lines.append(f"unexpected codes while marked: {unknown} (wiring or channel order)")

    # --- Net energy per task decision for downstream (negative mean clamped to 0) ---
    measure_dir = environment.out_dir(env, "measure")
    out_file, data_file = os.path.join(measure_dir, OUT_FILE), os.path.join(measure_dir, DATA_FILE)
    os.makedirs(measure_dir, exist_ok=True)
    with open(data_file, "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["block", "energy_uJ", "energy_std_uJ"])
        for block, e in task_energy.items():
            m, s = mean_std(e)
            out.writerow([block, f"{max(m, 0.0):.6g}", f"{s:.6g}"])

    # --- Report ---
    print("\n".join(lines))
    with open(out_file, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"energy saved to {out_file} and {data_file}")


if __name__ == "__main__":
    main()
