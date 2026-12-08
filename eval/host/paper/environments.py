#!/usr/bin/env python3
"""Environments figure: a characteristic excerpt of the harvested power of every environment, one panel each (PGF + PDF preview).
Reads eval/data/<env>.csv as prepare does.
The excerpt is the window whose mean is closest to the median window mean and whose spread and high values are closest to their ACTIVITY_QUANTILE quantile.
Writes eval/out/common/environments.{pgf,pdf}.
Run from the project root:
    python3 eval/host/paper/environments.py [--env NAME ...] [--start NAME=SECONDS ...] [--window SECONDS]
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper  # noqa: E402  (style, data readers; sets the pgf backend)
from paper import plt, environment  # noqa: E402

# ---------------- Settings ----------------
WINDOW_S = 10.0              # excerpt length (s)
WINDOW_STEP_S = 1.0          # candidate window step (s)
HIGH_QUANTILE = 0.95         # a window's "high values" feature
ACTIVITY_QUANTILE = 0.75     # target for spread/high values: above median, to show dynamics
Y_MARGIN = 0.1               # fraction of the excerpt range
GRID_COLS = 2                # panels per row
PANEL_HEIGHT_IN = 1.3        # row height incl. labels (in); width: paper.COLUMN_WIDTH_IN
LINE_WIDTH_PT = 0.6          # power trace (pt)

# ---------------- Fixed constants ----------------
HARVESTERS = {               # Table 3 of the paper
    "cars": "piezoelectric",
    "jogging": "piezoelectric",
    "office": "solar",
    "stairs": "solar",
}
OUT_NAME = "environments"    # environment.COMMON_DIR/OUT_NAME.{pgf,pdf}


# ---------------- Data ----------------

def typical_start(t, p, window):
    """Return the start (s) of the window whose (mean, std, high quantile) is closest to the targets, each feature scaled by its interquartile range."""
    starts = np.arange(t[0], t[-1] - window, WINDOW_STEP_S)
    feats = []
    for s in starts:
        w = p[(t >= s) & (t < s + window)]
        feats.append((w.mean(), w.std(), np.quantile(w, HIGH_QUANTILE)))
    feats = np.array(feats)
    q1, med, q3 = np.quantile(feats, (0.25, 0.5, 0.75), axis=0)
    target = np.quantile(feats, ACTIVITY_QUANTILE, axis=0)
    target[0] = med[0]
    dist = np.sum(np.abs(feats - target) / np.maximum(q3 - q1, 1e-12), axis=1)
    return float(starts[np.argmin(dist)])


# ---------------- Figure ----------------

def environments(envs, starts, window):
    """Build and save the excerpts figure (starts: forced env -> s)."""
    paper.announce(OUT_NAME)
    n_rows = -(-len(envs) // GRID_COLS)
    fig, axes = plt.subplots(n_rows, GRID_COLS, figsize=(paper.COLUMN_WIDTH_IN, PANEL_HEIGHT_IN * n_rows),
                             squeeze=False)
    for ax in axes.flat[len(envs):]:
        ax.set_visible(False)
    for ax, env in zip(axes.flat, envs):
        t, p = paper.load_trace(env)
        s = starts.get(env)
        s = typical_start(t, p, window) if s is None else s
        keep = (t >= s) & (t <= s + window)
        ax.plot(t[keep] - s, p[keep], color=paper.TRACE_COLOR, linewidth=LINE_WIDTH_PT)
        ax.margins(y=Y_MARGIN)
        ax.grid(True)
        name = paper.source(env)
        label = paper.tt(name) + (f" ({HARVESTERS[name]})" if name in HARVESTERS else "")
        ax.set_title(label, loc="left", fontsize=paper.SMALL_FONT_SIZE_PT, pad=1.5)
        ax.locator_params(axis="y", nbins=3)
        ax.set_xlim(0.0, window)
        ax.set_xlabel(r"Time (s)", fontsize=paper.SMALL_FONT_SIZE_PT, labelpad=1.0)
        ax.set_ylabel(r"Power ($\mu$W)", fontsize=paper.SMALL_FONT_SIZE_PT, labelpad=1.0)
        print(f"{env}: excerpt [{s:.1f}, {s + window:.1f}] s")
    fig.tight_layout(pad=0.2, h_pad=0.3, w_pad=0.6)
    paper.save_to(fig, os.path.join(environment.COMMON_DIR, OUT_NAME))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--env", nargs="+", help="environments, in panel order (default: every env_<name>.h)")
    parser.add_argument("--start", nargs="+", default=[], metavar="NAME=SECONDS",
                        help="start of the excerpt of an environment (default: its most characteristic window)")
    parser.add_argument("--window", type=float, default=WINDOW_S, help=f"length of the excerpts (s, default: {WINDOW_S})")
    args = parser.parse_args()
    envs = args.env or environment.all_envs()
    starts = {}
    for item in args.start:
        name, _, value = item.partition("=")
        if name not in envs or not value:
            sys.exit(f"invalid --start {item}: expected NAME=SECONDS with NAME among {', '.join(envs)}")
        starts[name] = float(value)

    paper.setup()
    environments(envs, starts, args.window)
    print(f"figure in {environment.COMMON_DIR}/{OUT_NAME}.pdf")


if __name__ == "__main__":
    main()
