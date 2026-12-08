#!/usr/bin/env python3
"""Robustness figure: the PL and VS skills of every method in one environment along each sweep of robust.py (sensor rate, jitter, outages), as PGF + PDF preview.

Skills are over nominal persistence, a fixed reference along a sweep:
100 x (1 - S / S_persistence,nominal); so each method's fall is shown independently of how persistence degrades.
Rows: scores; columns: sweeps, degradation growing rightwards.
Reads eval/out/<env>/robust/results.csv; writes eval/out/<env>/paper/robustness.{pgf,pdf}.
Also prints each method's largest relative loss in the other environments.
Run from the project root:
    python3 eval/host/paper/robustness.py [--env NAME] [--method NAME ...]
"""

import argparse
import os
import sys

import numpy as np
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "robust"))
import paper  # noqa: E402  (style, data readers, colours; sets the pgf backend)
from paper import environment  # noqa: E402
import robust  # noqa: E402  (sweeps, nominal points)

# ---------------- Settings ----------------
DEFAULT_ENV = "jogging_0"    # short repeating patterns: most affected by perturbations
HEIGHT_RATIO = 0.70          # height / width (width: paper.COLUMN_WIDTH_IN)
MARKER_SIZE = 2.0            # pt
RIGHT_MARGIN = 0.02          # fraction of width, for the last column's wide x label
LEGEND_COLUMNS = 5
DEFAULT_METHODS = ["model", "persistence", "ar", "ewma", "mlp"]
REFERENCE_COLOR = "#8c8c8c"  # persistence (no colour in skills.py)
SCORES = (("pl", r"PL gain (\%)"), ("vs", r"VS gain (\%)"))
RECORDED_RATE_HZ = 100.0     # eval/data traces (README)
SWEEP_AXES = {               # sweep -> x label, value scale, log, reversed, ticks (scaled)
    "sample-rate":  (r"Sensor rate (Hz)", RECORDED_RATE_HZ, True, True, [100, 20, 4]),
    "jitter":       (r"Jitter (\%)", 100.0, False, False, [0, 25, 50]),
    "outage-share": (r"Samples lost (\%)", 100.0, False, False, [0, 25, 50]),
}

# ---------------- Fixed constants ----------------
OUT_NAME = "robustness"      # eval/out/<env>/paper/OUT_NAME.{pgf,pdf}
CSV_NAME = "results.csv"


def read(env):
    """Return {(sweep, method): (sorted values, {score: means})}."""
    t = paper.read_table(os.path.join(environment.out_dir(env, "robust"), CSV_NAME))
    out = {}
    for sweep, method in dict.fromkeys(zip(t["sweep"], t["method"])):
        sel = np.array([s == sweep and m == method for s, m in zip(t["sweep"], t["method"])])
        order = np.argsort(t["value"][sel])
        out[(sweep, method)] = (t["value"][sel][order], {s: t[s][sel][order] for s, _ in SCORES})
    return out


def nominal_score(data, sweep, method, score):
    """Return the score of method at the nominal point of sweep."""
    values, scores = data[(sweep, method)]
    return scores[score][np.flatnonzero(np.isclose(values, robust.NOMINAL[sweep]))[0]]


def figure_robustness(env, methods):
    """Build and save the figure of env: one row per score, one column per sweep."""
    paper.announce(f"{env}/{OUT_NAME}")
    data = read(env)
    order = [m for m in dict.fromkeys(m for (_, m) in data) if m != paper.SKILL_REFERENCE]
    colors = {m: paper.METHOD_COLORS[k % len(paper.METHOD_COLORS)] for k, m in enumerate(order)}   # as skills.py
    colors[paper.SKILL_REFERENCE] = REFERENCE_COLOR
    sweeps = list(SWEEP_AXES)

    fig, axes = paper.figure(ratio=HEIGHT_RATIO, nrows=len(SCORES), ncols=len(sweeps), squeeze=False)
    for r, (score, ylabel) in enumerate(SCORES):
        for c, sweep in enumerate(sweeps):
            ax = axes[r, c]
            label, scale, log, reverse, ticks = SWEEP_AXES[sweep]
            ref = nominal_score(data, sweep, paper.SKILL_REFERENCE, score)
            for m in methods:
                x, scores = data[(sweep, m)]
                skill = 100.0 * (1.0 - scores[score] / ref)
                ax.plot(x * scale, skill, "o-", color=colors[m], markersize=MARKER_SIZE)
                print(f"{score} {sweep} {m}: " + ", ".join(f"{v * scale:g}: {s:+.1f}" for v, s in zip(x, skill)))
            ax.axhline(0.0, color="black", linewidth=0.5)
            if log:
                ax.set_xscale("log")
            ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
            ax.minorticks_off()
            if reverse:
                ax.invert_xaxis()
            ax.grid(True)
            if r == len(SCORES) - 1:
                ax.set_xlabel(label)
            if c == 0:
                ax.set_ylabel(ylabel)
    handles = [Line2D([], [], color=colors[m], marker="o", markersize=MARKER_SIZE, label=paper.tt(m)) for m in methods]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=LEGEND_COLUMNS,
               columnspacing=0.8, handlelength=1.0, handletextpad=0.5)
    fig.tight_layout(pad=0.2, h_pad=0.5, w_pad=0.4, rect=(0.0, 0.0, 1.0 - RIGHT_MARGIN, 1.0))
    fig.align_ylabels(axes[:, 0])
    paper.save(fig, env, OUT_NAME)


def print_other_losses(env, methods):
    """Print each method's largest loss 100 x (S / S_nominal - 1), PL and VS, in every other environment with results."""
    others = [e for e in environment.all_envs()
              if e != env and os.path.exists(os.path.join(environment.out_dir(e, "robust"), CSV_NAME))]
    for e in others:
        data = read(e)
        for m in methods:
            worst = []
            for score, _ in SCORES:
                losses = [(100.0 * (s / nominal_score(data, sw, m, score) - 1.0), sw, v)
                          for sw in SWEEP_AXES for v, s in zip(data[(sw, m)][0], data[(sw, m)][1][score])]
                worst.append(max(losses))
            print(f"other {e} {m}: largest loss PL {worst[0][0]:.1f} % ({worst[0][1]} {worst[0][2]:g}), "
                  f"VS {worst[1][0]:.1f} % ({worst[1][1]} {worst[1][2]:g})")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--env", default=DEFAULT_ENV, help=f"environment drawn (default: {DEFAULT_ENV})")
    parser.add_argument("--method", nargs="+", default=DEFAULT_METHODS, help="methods drawn, in order")
    args = parser.parse_args()
    if not os.path.exists(os.path.join(environment.out_dir(args.env, "robust"), CSV_NAME)):
        sys.exit(f"no robustness results for {args.env}: run eval/host/robust/robust.py first")

    paper.setup()
    figure_robustness(args.env, args.method)
    print_other_losses(args.env, args.method)
    print(f"figure in {environment.out_dir(args.env, paper.OUT_SUB)}/{OUT_NAME}.pdf")


if __name__ == "__main__":
    main()
