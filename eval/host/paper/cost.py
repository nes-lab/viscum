#!/usr/bin/env python3
"""Cost figure: the energy of one prediction on the device and the size of each method's model in flash, grouped by environment (PGF + PDF preview).

Energy: mean net energy of one multi-level prediction, from eval/out/<env>/measure/report.txt.
Flash: static parameter size, from eval/out/<env>/prepare/report.txt.
Also prints the paper's cost table (time, energy, peak RAM from deploy/report.txt, flash) from the same numbers.
Writes eval/out/common/cost.{pgf,pdf}.
Run from the project root:
    python3 eval/host/paper/cost.py [--env NAME ...]
"""

import argparse
import os
import re
import sys

import numpy as np
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper  # noqa: E402  (style, data readers, colours; sets the pgf backend)
from paper import environment  # noqa: E402

# ---------------- Settings ----------------
HEIGHT_RATIO = 0.7           # height / width (width: paper.COLUMN_WIDTH_IN)
GROUP_WIDTH = 0.9            # bar group width per environment (1: touching)
BAR_ALPHA = 0.8              # as skills.py
SEPARATOR_WIDTH_PT = 0.5     # lines between environments (pt)
VALUE_FONT_PT = 4            # bar value labels (pt)
VALUE_PAD_PT = 1.0           # bar-to-label gap (pt)
ENERGY_BOTTOM = 1.0          # uJ, below the cheapest prediction
ENERGY_HEADROOM = 2.5        # axis top / max energy (log axis: room for labels)
FLASH_MARGIN = 0.15          # room above max flash (fraction of range)
METHODS = ["model", "persistence", "ar", "ewma", "mlp"]   # legend order
REFERENCE_COLOR = "#8c8c8c"  # persistence (no colour in skills.py)
KB = 1000.0

# ---------------- Fixed constants ----------------
OUT_NAME = "cost"            # environment.COMMON_DIR/OUT_NAME.{pgf,pdf}
REPORT = "report.txt"        # measure, deploy and prepare reports
BLOCK = "multi"              # multi-level prediction block


def block_rows(path, header):
    """Return {method: text after the first "|"} for the BLOCK rows of the first table in path whose header starts with header."""
    rows, in_table, in_block = {}, False, False
    with open(path) as f:
        for line in f:
            if line.startswith(header):
                if rows:
                    break
                in_table = True
                continue
            if not in_table:
                continue
            words = line.split()
            if not words:
                break
            if "|" not in line:                  # block title: "multi", "unit (1 level)", ...
                in_block = words[0] == BLOCK
                continue
            if in_block:
                name, rest = line.split("|", 1)
                rows[name.split()[0]] = rest
    if not rows:
        sys.exit(f"no {BLOCK} block in {path}")
    return rows


def numbers(text):
    """Return the numbers in text."""
    return [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", text)]


def read(env):
    """Return {method: {time_ms, energy_uJ, ram_B, flash_B}} of env."""
    measure = block_rows(os.path.join(environment.out_dir(env, "measure"), REPORT), " prediction  method")
    deploy = block_rows(os.path.join(environment.out_dir(env, "deploy"), REPORT), " prediction  method")
    flash, in_table = {}, False
    with open(os.path.join(environment.out_dir(env, "prepare"), REPORT)) as f:
        for line in f:                           # table "methods": method | static (B) | RAM (B) | ...
            if "static (B)" in line:
                in_table = True
            elif in_table:
                if not line.strip():
                    break
                name, static = line.split("|")[:2]
                flash[name.split()[0]] = float(static)
    out = {}
    for m in METHODS:
        cols = measure[m].split("|")
        # measure: samples covered | current power | time ± std | energy ± std  net ± std
        time_us = numbers(cols[2])[0]
        net_uJ = numbers(cols[3])[2]
        # deploy: time | state buffers stack | RAM mean ± std max | count
        ram_max_B = numbers(deploy[m].split("|")[2])[-1]
        out[m] = {"time_ms": time_us / 1000.0, "energy_uJ": net_uJ, "ram_B": ram_max_B, "flash_B": flash[m]}
    return out


def energy_text(v):
    """Format an energy in uJ (table and bars)."""
    return f"{v:.1f}" if v >= 10.0 else f"{v:.2f}"


def print_table(envs, data):
    """Print the paper's cost table rows (LaTeX)."""
    print("table: time (ms) per env | energy (uJ) per env | peak RAM over envs (kB) | flash (kB) per env")
    for m in METHODS:
        time = [f"{data[e][m]['time_ms']:.2f}" for e in envs]
        energy = [energy_text(data[e][m]["energy_uJ"]) for e in envs]
        ram = max(data[e][m]["ram_B"] for e in envs) / KB
        flash = [f"{data[e][m]['flash_B'] / KB:.1f}" for e in envs]
        print(f"{paper.DISPLAY_NAMES.get(m, m):<12}& " + " & ".join(time + energy + [f"{ram:.1f}"] + flash) + r" \\")


def figure_cost(envs):
    """Build and save the figure: bars per environment and method; energy (top, log) and flash (bottom)."""
    paper.announce(OUT_NAME)
    data = {e: read(e) for e in envs}
    print_table(envs, data)
    ordered = [m for m in METHODS if m != paper.SKILL_REFERENCE]   # same colours as skills.py
    colors = {m: paper.METHOD_COLORS[k % len(paper.METHOD_COLORS)] for k, m in enumerate(ordered)}
    colors[paper.SKILL_REFERENCE] = REFERENCE_COLOR

    panels = (("energy_uJ", 1.0, r"Energy (\textmu J)", True, energy_text),
              ("flash_B", KB, r"Flash (kB)", False, "{:.1f}".format))
    fig, axes = paper.figure(ratio=HEIGHT_RATIO, nrows=len(panels), sharex=True)
    w = GROUP_WIDTH / len(METHODS)
    for ax, (key, scale, ylabel, log, fmt) in zip(axes, panels):
        top = 0.0
        for k, m in enumerate(METHODS):
            x = np.arange(len(envs)) + (k - 0.5 * (len(METHODS) - 1)) * w
            values = [data[e][m][key] / scale for e in envs]
            top = max(top, max(values))
            bars = ax.bar(x, values, width=w, color=colors[m], alpha=BAR_ALPHA, linewidth=0)
            ax.bar_label(bars, labels=[f"${fmt(v)}$" for v in values],
                         padding=VALUE_PAD_PT, fontsize=VALUE_FONT_PT)
        if log:
            ax.set_yscale("log")
            ax.set_ylim(ENERGY_BOTTOM, top * ENERGY_HEADROOM)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:g}$"))
        else:
            ax.set_ylim(0.0, top * (1.0 + FLASH_MARGIN))
        for x in np.arange(len(envs) - 1) + 0.5:                 # separate the environments
            ax.axvline(x, color="black", linewidth=SEPARATOR_WIDTH_PT)
        ax.grid(True, axis="y")
        ax.set_ylabel(ylabel)
    axes[-1].set_xticks(range(len(envs)), [paper.tt(paper.source(e)) for e in envs])
    axes[-1].set_xlim(-0.5, len(envs) - 0.5)
    handles = [Patch(color=colors[m], alpha=BAR_ALPHA, label=paper.tt(m)) for m in METHODS]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(METHODS),
               columnspacing=1.0, handlelength=1.2)
    fig.tight_layout(pad=0.2, h_pad=0.4)
    fig.align_ylabels(axes)
    paper.save_to(fig, os.path.join(environment.COMMON_DIR, OUT_NAME))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--env", nargs="+", help="environments, in group order (default: every env_<name>.h "
                                                 "with a measure report)")
    args = parser.parse_args()
    envs = args.env or [e for e in environment.all_envs()
                        if os.path.exists(os.path.join(environment.out_dir(e, "measure"), REPORT))]
    if not envs:
        sys.exit("no environment with a measure report: run eval/host/measure/measure.py first")

    paper.setup()
    figure_cost(envs)
    print(f"figure in {environment.COMMON_DIR}/{OUT_NAME}.pdf")


if __name__ == "__main__":
    main()
