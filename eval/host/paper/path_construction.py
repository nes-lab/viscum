#!/usr/bin/env python3
"""Path construction figure: how the levels of one sampled path are set (synthetic shapes, PGF + PDF preview).
Three panels share a time axis, each with the observed prefix (last delta_0 s, ending at p_now) and three motifs split at t_1, t_2, coloured by regime:
  (a) no level adjustment: shapes e_k as stored (start at 0), off by b_0;
  (b) chained (tau_r = 0): each motif starts where the previous ended (level b_k), so the level drifts;
  (c) chained and centered: slides from b_k to the regime-centered c_k with time constant tau_r; horizon H at tau_1(H) in the second motif.
Writes eval/out/common/path_construction.{pgf,pdf}.
Run from the project root:
    python3 eval/host/paper/path_construction.py
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper  # noqa: E402  (style, colours; sets the pgf backend)
from paper import plt, environment  # noqa: E402

# ---------------- Settings ----------------
PANEL_H_IN = 0.8             # panel value-range height (in); width: paper.COLUMN_WIDTH_IN
AXIS_H_IN = 0.36             # extra height of the last panel for dimensions and time axis (in)
HSPACE = 0.32                # room for titles (fraction of mean panel height)
ANNOT_FONT_PT = 7            # annotations and panel titles (pt)
PATH_LW = 1.3                # path and observed prefix (pt)
GUIDE_LW = 0.4               # motif boundaries, t_now, horizon (pt)
OBS_COLOR = "0.55"           # observed trace before the prefix
REGIMES = (2, 0, 4)          # regime per motif (paper.regime_color)

# Synthetic path (time in s, value in arbitrary units)
DELTA0 = 0.6                 # elapsed time of the motif in progress
DURATIONS = (1.4, 1.2, 1.4)  # d_k (the first includes delta_0)
HIST_S = 0.8                 # observed trace shown before the prefix
TAU_R = 0.9
HORIZON = 1.45               # H from t_now, inside the second motif
CENTERED_GAPS = (0.7, 0.95, 1.2)  # b_k - c_k (chained level drifts above)
B0 = 0.8                     # b_0: prefix start value
PREFIX_NOISE = 0.02
SEED = 3
N_POINTS = 200               # per motif
N_OBS = 50                   # per observed segment

# ---------------- Fixed constants ----------------
OUT_NAME = "path_construction"   # environment.COMMON_DIR/OUT_NAME.{pgf,pdf}
GUIDE_DOTTED = (0, (1, 1.5))
TITLES = (r"(a) No level adjustment: $e_k$",
          r"(b) Chained ($\tau_r = 0$): $b_k + e_k$",
          r"(c) Chained and centered: $c_k + e_k + (b_k - c_k)\,e^{-H/\tau_r}$")


# ---------------- Shapes ----------------

def _peak(t):
    """First exemplar before shifting its start to 0."""
    return 1.1 * np.exp(-((t - 0.38) / 0.22) ** 2) + 0.35 * t


def e0(t):
    """First exemplar: a peak, then a slow rise (0 at start)."""
    return _peak(t) - _peak(0.0)


def e1(t):
    """Second exemplar: a broad bump on a rise."""
    return 0.8 * np.sin(np.pi * t / DURATIONS[1]) ** 2 + 0.3 * t


def e2(t):
    """Third exemplar: a damped oscillation on a rise."""
    return 0.5 * np.sin(2 * np.pi * t / 0.9) * np.exp(-1.2 * t) + 0.25 * t


def e_prev(t):
    """Closed motif before the prefix, relative to its end."""
    return 0.25 * (1.0 + np.cos(np.pi * t / HIST_S))


SHAPES = (e0, e1, e2)


# ---------------- Construction ----------------

class Path:
    """Times and levels of the synthetic path."""

    def __init__(self):
        # Motif boundaries (from t_now), chained levels b_k, centered levels c_k
        self.starts = [0.0, DURATIONS[0] - DELTA0]
        self.starts.append(self.starts[1] + DURATIONS[1])
        self.t_end = self.starts[2] + DURATIONS[2]
        self.chained = [B0]
        for k in (1, 2):
            self.chained.append(self.chained[-1] + SHAPES[k - 1](DURATIONS[k - 1]) - SHAPES[k](0.0))
        self.centered = [b - g for b, g in zip(self.chained, CENTERED_GAPS)]
        self.p_now = B0 + e0(DELTA0)

    def motif(self, k):
        """Return (h from t_now, motif time tau) of motif k from t_now on."""
        tau = np.linspace(DELTA0 if k == 0 else 0.0, DURATIONS[k], N_POINTS)
        return self.starts[k] + tau - tau[0], tau

    def final(self, k, h, tau):
        """Return the panel (c) path of motif k at times h."""
        return self.centered[k] + SHAPES[k](tau) + (self.chained[k] - self.centered[k]) * np.exp(-h / TAU_R)

    def curves(self):
        """Return all drawn values (for the value range)."""
        out = [B0 + e_prev(np.linspace(0.0, HIST_S, N_OBS)), B0 + e0(np.linspace(0.0, DELTA0, N_OBS))]
        for k, shape in enumerate(SHAPES):
            h, tau = self.motif(k)
            out += [shape(tau), self.chained[k] + shape(tau), self.final(k, h, tau)]
        return np.concatenate(out)


# ---------------- Figure ----------------

def double_arrow(ax, x0, y0, x1, y1):
    """Draw a thin double-headed arrow."""
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="<->", linewidth=0.5, shrinkA=0, shrinkB=0,
                                mutation_scale=5, color="black"))


def text(ax, x, y, s, **kw):
    """Write s in the annotation font."""
    ax.text(x, y, s, fontsize=ANNOT_FONT_PT, **kw)


def draw_observed(ax, rng):
    """Draw the closed motif, then the prefix ending at p_now (noise tapers to 0)."""
    t = np.linspace(0.0, HIST_S, N_OBS)
    ax.plot(t - HIST_S - DELTA0, B0 + e_prev(t) + PREFIX_NOISE * rng.standard_normal(N_OBS),
            color=OBS_COLOR, linewidth=0.6)
    tau = np.linspace(0.0, DELTA0, N_OBS)
    ax.plot(tau - DELTA0, B0 + e0(tau) + PREFIX_NOISE * (1.0 - tau / DELTA0) * rng.standard_normal(N_OBS),
            color="black", linewidth=PATH_LW, zorder=4)


def draw_guides(ax, path, y0, y1):
    """Draw t_now (solid) and boundaries t_1, t_2 (dotted)."""
    ax.plot([0.0, 0.0], [y0, y1], color="black", linewidth=GUIDE_LW)
    for x in path.starts[1:]:
        ax.plot([x, x], [y0, y1], color="0.4", linewidth=GUIDE_LW, linestyle=GUIDE_DOTTED)


def mark_p_now(ax, path, span):
    """Mark p_now with a labelled dot."""
    ax.plot([0.0], [path.p_now], marker="o", markersize=2.5, color="black", zorder=5)
    text(ax, 0.05, path.p_now + 0.04 * span, r"$p_\text{now}$", ha="left", va="bottom")


def figure_path_construction():
    """Draw and save the three panels."""
    rng = np.random.default_rng(SEED)
    path = Path()
    values = path.curves()
    span = values.max() - values.min()
    y_lo, y_hi = values.min() - 0.06 * span, values.max() + 0.06 * span
    extra = AXIS_H_IN / PANEL_H_IN * (y_hi - y_lo)          # value range of panel (c)'s extra height
    x_lo, x_hi = -HIST_S - DELTA0 - 0.05, path.t_end + 0.15

    fig, axes = plt.subplots(3, 1, figsize=(paper.COLUMN_WIDTH_IN, 3 * PANEL_H_IN + AXIS_H_IN),
                             gridspec_kw=dict(height_ratios=(PANEL_H_IN, PANEL_H_IN, PANEL_H_IN + AXIS_H_IN),
                                              hspace=HSPACE))
    for ax, title in zip(axes, TITLES):
        ax.set_axis_off()
        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(y_lo, y_hi)
        ax.set_title(title, loc="left", fontsize=ANNOT_FONT_PT, pad=2)
        draw_observed(ax, rng)
        draw_guides(ax, path, y_lo, y_hi)
    axes[2].set_ylim(y_lo - extra, y_hi)

    # (a) Stored shapes, zero level, gap b_0 between e_0(delta_0) and p_now
    ax = axes[0]
    ax.plot([0.0, x_hi], [0.0, 0.0], color="0.4", linewidth=GUIDE_LW, linestyle=GUIDE_DOTTED)
    text(ax, x_hi, 0.02 * span, "$0$", ha="right", va="bottom")
    for k, shape in enumerate(SHAPES):
        h, tau = path.motif(k)
        ax.plot(h, shape(tau), color=paper.regime_color(REGIMES[k]), linewidth=PATH_LW)
        text(ax, 0.5 * (h[0] + h[-1]), y_hi, f"$e_{k}$", color=paper.regime_color(REGIMES[k]),
             ha="center", va="top")
    double_arrow(ax, 0.07, e0(DELTA0), 0.07, path.p_now)
    text(ax, 0.11, 0.5 * (e0(DELTA0) + path.p_now), "$b_0$", ha="left", va="center")
    mark_p_now(ax, path, span)

    # (b) Chained path
    ax = axes[1]
    for k, shape in enumerate(SHAPES):
        h, tau = path.motif(k)
        ax.plot(h, path.chained[k] + shape(tau), color=paper.regime_color(REGIMES[k]), linewidth=PATH_LW)
    mark_p_now(ax, path, span)

    # (c) Chained-to-centered slide; each motif starts at the previous end so a vertical stroke in its colour shows the jump
    ax = axes[2]
    end = None
    for k in range(len(SHAPES)):
        h, tau = path.motif(k)
        v = path.final(k, h, tau)
        if end is not None:
            h, v = np.concatenate(([h[0]], h)), np.concatenate(([end], v))
        ax.plot(h, v, color=paper.regime_color(REGIMES[k]), linewidth=PATH_LW, zorder=4)
        end = v[-1]
    mark_p_now(ax, path, span)
    v_h = path.final(1, np.array(HORIZON), HORIZON - path.starts[1])
    ax.plot([HORIZON, HORIZON], [y_lo - 0.55 * extra, y_hi], color="0.4", linewidth=GUIDE_LW,
            linestyle=(0, (4, 1.5, 1, 1.5)))
    ax.plot([HORIZON], [v_h], marker="o", markersize=2.5, color="black", zorder=5)
    text(ax, HORIZON - 0.05, v_h + 0.03 * span, r"$\hat{p}_1(H)$", ha="right", va="bottom")

    # Dimensions delta_0, tau_1(H) and time axis below panel (c)
    y_dim, y_axis = y_lo - 0.15 * extra, y_lo - 0.55 * extra
    ax.plot([-DELTA0, -DELTA0], [y_dim - 0.04 * span, B0], color="0.4", linewidth=GUIDE_LW, linestyle=GUIDE_DOTTED)
    ax.plot([0.0, 0.0], [y_axis, y_lo], color="black", linewidth=GUIDE_LW)
    for x in path.starts[1:]:
        ax.plot([x, x], [y_axis, y_lo], color="0.4", linewidth=GUIDE_LW, linestyle=GUIDE_DOTTED)
    double_arrow(ax, -DELTA0, y_dim, 0.0, y_dim)
    text(ax, -DELTA0 / 2, y_dim + 0.03 * span, r"$\delta_0$", ha="center", va="bottom")
    double_arrow(ax, path.starts[1], y_dim, HORIZON, y_dim)
    text(ax, 0.5 * (path.starts[1] + HORIZON), y_dim + 0.03 * span, r"$\tau_1(H)$", ha="center", va="bottom")
    ax.annotate("", xy=(x_hi, y_axis), xytext=(x_lo, y_axis),
                arrowprops=dict(arrowstyle="->", linewidth=0.5, mutation_scale=6, shrinkA=0, shrinkB=0))
    for x, name in ((0.0, r"$t_\text{now}$"), (path.starts[1], "$t_1$"), (path.starts[2], "$t_2$"),
                    (HORIZON, r"$t_\text{now} + H$")):
        text(ax, x, y_axis - 0.04 * span, name, ha="center", va="top")
    text(ax, x_hi, y_axis - 0.04 * span, "time", ha="right", va="top")

    height = 3 * PANEL_H_IN + AXIS_H_IN
    fig.subplots_adjust(left=0.01, right=0.99, top=1.0 - 0.18 / height, bottom=0.01)
    paper.save_to(fig, os.path.join(environment.COMMON_DIR, OUT_NAME))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args()
    paper.setup()
    figure_path_construction()
    print(f"figure in {environment.COMMON_DIR}/{OUT_NAME}.pdf")


if __name__ == "__main__":
    main()
