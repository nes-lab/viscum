#!/usr/bin/env python3
"""Skills figure: the PL and VS skills over persistence of every method, grouped by environment (PGF + PDF preview).
Reads eval/out/<env>/prepare/eval/metrics.csv and vs.csv.
PL skill over the whole horizon grid: 1 - sum PL(method) / sum PL(persistence); VS skill from vs.csv; means over runs.
Writes eval/out/common/skills.{pgf,pdf}.
Run from the project root:
    python3 eval/host/paper/skills.py [--env NAME ...]
"""

import argparse
import os
import sys

import numpy as np
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper  # noqa: E402  (style, data readers, colours; sets the pgf backend)
from paper import environment  # noqa: E402

# ---------------- Settings ----------------
HEIGHT_RATIO = 0.7           # height / width (width: paper.COLUMN_WIDTH_IN)
GROUP_WIDTH = 0.9            # bar group width per environment (1: touching)
BAR_ALPHA = 0.8              # as skill.png
SEPARATOR_WIDTH_PT = 0.5     # lines between environments (pt)
VALUE_FONT_PT = 4            # bar labels (pt), small enough to fit a bar
VALUE_DECIMALS = 1
VALUE_PAD_PT = 1.0           # bar-to-label gap (pt)
VALUE_MARGIN = 0.15          # room for labels (fraction of range)

# ---------------- Fixed constants ----------------
OUT_NAME = "skills"          # environment.COMMON_DIR/OUT_NAME.{pgf,pdf}
PANELS = (("pl", r"PL gain (\%)"), ("vs", r"VS gain (\%)"))


def figure_skills(envs):
    """Build and save the skills figure (bars per environment and method, a panel per score)."""
    paper.announce(OUT_NAME)
    data = {}
    for env in envs:
        methods, data[env] = paper.grid_skills(env)
        print(f"{env}: " + ", ".join(f"{m} PL {s['pl']:.1f} VS {s['vs']:.1f}" for m, s in data[env].items()
                                     if m != paper.SKILL_REFERENCE))
    methods = [m for m in paper.grid_skills(envs[0])[0] if m != paper.SKILL_REFERENCE]   # colour order of skill.png
    colors = {m: paper.METHOD_COLORS[k % len(paper.METHOD_COLORS)] for k, m in enumerate(methods)}

    fig, axes = paper.figure(ratio=HEIGHT_RATIO, nrows=len(PANELS), sharex=True)
    w = GROUP_WIDTH / len(methods)
    for ax, (score, ylabel) in zip(axes, PANELS):
        for k, m in enumerate(methods):
            x = np.arange(len(envs)) + (k - 0.5 * (len(methods) - 1)) * w
            values = [data[e][m][score] if m in data[e] else np.nan for e in envs]
            bars = ax.bar(x, values, width=w, color=colors[m], alpha=BAR_ALPHA, linewidth=0)
            ax.bar_label(bars, labels=["" if np.isnan(v) else f"${v:.{VALUE_DECIMALS}f}$" for v in values],
                         padding=VALUE_PAD_PT, fontsize=VALUE_FONT_PT)
        ax.margins(y=VALUE_MARGIN)
        ax.axhline(0.0, color="black", linewidth=0.5)
        for x in np.arange(len(envs) - 1) + 0.5:                 # separate the environments
            ax.axvline(x, color="black", linewidth=SEPARATOR_WIDTH_PT)
        ax.grid(True, axis="y")
        ax.set_ylabel(ylabel)
    axes[-1].set_xticks(range(len(envs)), [paper.tt(paper.source(e)) for e in envs])
    axes[-1].set_xlim(-0.5, len(envs) - 0.5)
    handles = [Patch(color=colors[m], alpha=BAR_ALPHA, label=paper.tt(m)) for m in methods]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(methods))
    fig.tight_layout(pad=0.2, h_pad=0.4)
    fig.align_ylabels(axes)
    paper.save_to(fig, os.path.join(environment.COMMON_DIR, OUT_NAME))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--env", nargs="+", help="environments, in group order (default: every env_<name>.h "
                                                 "with evaluation results)")
    args = parser.parse_args()
    envs = args.env or [e for e in environment.all_envs()
                        if os.path.exists(os.path.join(environment.out_dir(e, "prepare"), "eval", "vs.csv"))]
    if not envs:
        sys.exit("no environment with evaluation results: run prepare first")

    paper.setup()
    figure_skills(envs)
    print(f"figure in {environment.COMMON_DIR}/{OUT_NAME}.pdf")


if __name__ == "__main__":
    main()
