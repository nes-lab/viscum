#!/usr/bin/env python3
"""Horizons figure: the PL skill over persistence of every method vs prediction horizon, one panel per environment (PGF + PDF preview).
Reads eval/out/<env>/prepare/eval/metrics.csv (mean over runs, ± std band).
Writes eval/out/common/horizons.{pgf,pdf}.
Run from the project root:
    python3 eval/host/paper/horizons.py [--env NAME ...]
"""

import argparse
import os
import sys

import numpy as np
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper  # noqa: E402  (style, data readers, colours; sets the pgf backend)
from paper import environment  # noqa: E402

# ---------------- Settings ----------------
GRID_COLS = 2                # panels per row (environments in reading order)
HEIGHT_RATIO = 0.8           # height / width (width: paper.COLUMN_WIDTH_IN)
MARKER_SIZE = 1.5            # pt
SHOW_STD = True              # ± std band over runs
Y_FLOOR = -50.0              # lowest skill shown (%); steeper curves leave the bottom

# ---------------- Fixed constants ----------------
OUT_NAME = "horizons"        # environment.COMMON_DIR/OUT_NAME.{pgf,pdf}


def curves(env):
    """Return (methods in metrics.csv order without the reference, {method: (horizon, skill %, std %)})."""
    metrics = paper.read_table(os.path.join(environment.out_dir(env, "prepare"), "eval", "metrics.csv"))
    names = metrics["method"]
    methods = [m for m in dict.fromkeys(names) if m != paper.SKILL_REFERENCE]
    out = {}
    for m in methods:
        sel = np.array([n == m for n in names])
        out[m] = (metrics["horizon"][sel], metrics["skill"][sel], metrics["skill_std"][sel])
    return methods, out


def figure_horizons(envs):
    """Build and save the skill-vs-horizon figure."""
    paper.announce(OUT_NAME)
    data = {env: curves(env)[1] for env in envs}
    methods = curves(envs[0])[0]                                 # colour order of skill.png
    colors = {m: paper.METHOD_COLORS[k % len(paper.METHOD_COLORS)] for k, m in enumerate(methods)}

    n_rows = -(-len(envs) // GRID_COLS)
    fig, axes = paper.figure(ratio=HEIGHT_RATIO, nrows=n_rows, ncols=GRID_COLS, sharex=True, squeeze=False)
    for i, ax in enumerate(axes.flat):
        if i >= len(envs):
            ax.set_visible(False)
            continue
        env = envs[i]
        for m in methods:
            if m not in data[env]:
                continue
            h, skill, std = data[env][m]
            if SHOW_STD:
                ax.fill_between(h, skill - std, skill + std, color=colors[m], alpha=paper.BAND_ALPHA, linewidth=0)
            ax.plot(h, skill, "o-", color=colors[m], markersize=MARKER_SIZE)
        ax.axhline(0.0, color="black", linewidth=0.5)
        ax.set_ylim(max(Y_FLOOR, ax.get_ylim()[0]), None)        # floor only panels going below it
        ax.set_title(paper.tt(paper.source(env)), pad=2)
        ax.grid(True)
        if i // GRID_COLS == n_rows - 1 or i + GRID_COLS >= len(envs):
            ax.set_xlabel(r"Horizon (s)")
        if i % GRID_COLS == 0:
            ax.set_ylabel(r"PL skill (\%)")
    axes[0, 0].set_xlim(0.0, None)
    handles = [Line2D([], [], color=colors[m], marker="o", markersize=MARKER_SIZE, label=paper.tt(m)) for m in methods]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(methods))
    fig.tight_layout(pad=0.2, h_pad=0.4, w_pad=0.4)
    fig.align_ylabels(axes[:, 0])
    paper.save_to(fig, os.path.join(environment.COMMON_DIR, OUT_NAME))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--env", nargs="+", help="environments, in panel order (default: every env_<name>.h "
                                                 "with evaluation results)")
    args = parser.parse_args()
    envs = args.env or [e for e in environment.all_envs()
                        if os.path.exists(os.path.join(environment.out_dir(e, "prepare"), "eval", "metrics.csv"))]
    if not envs:
        sys.exit("no environment with evaluation results: run prepare first")

    paper.setup()
    figure_horizons(envs)
    print(f"figure in {environment.COMMON_DIR}/{OUT_NAME}.pdf")


if __name__ == "__main__":
    main()
