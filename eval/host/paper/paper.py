#!/usr/bin/env python3
"""Paper figures: the figures of the Gnuplot scripts (prepare, downstream, tune) redrawn with matplotlib as PGF (document font) plus a PDF preview; shared style, readers and colours for the other paper scripts.
Reads eval/out/<env>/<step>/, writes eval/out/<env>/paper/.
Run from the project root:
    python3 eval/host/paper/paper.py [--env NAME] [FIGURE ...]
FIGURE: one of FIGURES (default: all); figures with missing data are skipped.
"""

import argparse
import csv
import os
import re
import sys

import matplotlib

matplotlib.use("pgf")
import matplotlib.pyplot as plt  # noqa: E402  (after the backend)
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import environment  # noqa: E402

# ---------------- Settings ----------------
COLUMN_WIDTH_IN = 241.14749 / 72.27   # acmart sigconf \columnwidth (pt -> in)
TEXT_WIDTH_IN = 506.295 / 72.27       # acmart sigconf \textwidth (pt -> in)
FONT_SIZE_PT = 8
SMALL_FONT_SIZE_PT = 7     # ticks and legends
LINE_WIDTH_PT = 1.0        # data lines
TEXSYSTEM = "pdflatex"     # PDF preview only; the .pgf is engine-independent
RASTER_DPI = 300           # rasterized layers (dense lines) in the PGF

# Regimes (prepare)
REGIME_COLS = 4            # panels per row
REGIME_ROW_IN = 1.45       # row height (in)

# Reconstruction (prepare)
RECON_SPAN_S = 10.0        # training trace tail shown (s)

# Snapshots (prepare)
SNAP_PANEL_IN = 0.75       # panel height per method (in)
SNAP_PAST_S = 2.0          # history before t_now (s)
SNAP_BANDS = ("95", "50")  # central intervals (% as in the fan files), widest first
SNAP_MEDIAN_LW = 1.0

# Checkpointing and transmission (downstream)
CKPT_WIDTH_IN = TEXT_WIDTH_IN - COLUMN_WIDTH_IN + 4.5 / 72.27   # once cropped, fills the page beside a tx figure, 2 pt apart
CKPT_HEIGHT_RATIO = 0.777  # height / column width: as tall as a tx figure (side by side)
TX_HEIGHT_RATIO = 0.787    # height / width
CKPT_LEGEND_SEP = 0.02     # panels-to-legend gap (fraction of width)
CKPT_HARVEST_RATIO = 0.6   # harvest panel / device panel height

# Utility (downstream)
UTIL_Y_FLOOR = -50.0       # lowest utility shown (%)
UTIL_Y_HEADROOM = 8.0      # above the highest curve (%)
SHADE_EDGE_LW = 0.6        # bounds of the model-best interval
SHADE_EDGE_STYLE = (0, (3, 2))

# Opacities
BAND_ALPHA = 0.15          # ± std bands
SHADE_ALPHA = 0.2          # model-best interval
LOST_ALPHA = 0.25          # lost computation (checkpointing)
OFF_ALPHA = 0.12           # device off (checkpointing)
USEFUL_ALPHA = 0.3         # computation kept (checkpointing)

# ---------------- Fixed constants ----------------
GOLDEN = (5 ** 0.5 - 1) / 2   # default height / width
OUT_SUB = "paper"             # eval/out/<env>/OUT_SUB/
PREAMBLE = "\n".join([
    r"\usepackage[T1]{fontenc}",
    r"\usepackage{lmodern}",
    r"\usepackage{amsmath}",
])
# Paper fonts (acmart), for width-critical figures: Latin Modern is wider than Libertine, so measure text with the fonts the paper will use
PAPER_PREAMBLE = "\n".join([
    r"\usepackage[T1]{fontenc}",
    r"\usepackage{libertine}",
    r"\usepackage[varqu]{zi4}",
    r"\usepackage[libertine]{newtxmath}",
    r"\usepackage{amsmath}",
])

# Shared colours (as the Gnuplot scripts)
POLICY_COLORS = {
    "always": "#8c8c8c",
    "stored": "#3a9e5c",
    "held":   "#e07b39",
    "model":  "#4f6fd4",
    "oracle": "#000000",
    "never":  "#8e44ad",
}
METHOD_COLORS = ["#4f6fd4", "#e07b39", "#3a9e5c", "#c0392b", "#8e44ad", "#8c8c8c"]   # eval/metrics.csv order
FAN_LIGHT, FAN_DARK = (0xe3, 0xe8, 0xf7), (0x4f, 0x6f, 0xd4)   # widest, narrowest fan band
TRACE_COLOR = POLICY_COLORS["model"]   # raw power traces
TRAIN_COLOR = "#e03131"                # training (overview, n-gram table)
RUNTIME_COLOR = "#7b2fd6"              # runtime (overview, n-gram table)
TASK_DONE_COLOR = "#1f9e1f"
# Checkpointing state backgrounds
SPAN_COLORS = {"off": "#7f7f7f", "useful": "#2ca02c", "lost": "red"}
THRESHOLD_COLORS = {"off": "red", "critical": "#ff8c00", "on": "#006400"}
CKPT_THRESHOLD_NAMES = {"on": "restart", "critical": "critical", "off": "brown-out"}

# Codes and indices of the downstream exports (config_downstream.h)
_DOWNSTREAM = environment.read_defines(environment.CONFIG_DOWNSTREAM)


def _downstream(name):
    """Return a config_downstream.h #define as a number."""
    value = environment.define(_DOWNSTREAM, name, environment.CONFIG_DOWNSTREAM)
    return float(value) if "." in value else int(value, 0)


# tx_utility.csv policies (mean, std column pairs after lambda), in TX_* index order
UTIL_POLICIES = sorted(["always", "stored", "held", "model", "oracle"], key=lambda name: _downstream(f"TX_{name.upper()}"))
UTIL_MARKED_LAMBDAS = (float(_downstream("TX_NET_LAMBDA_A")), float(_downstream("TX_NET_LAMBDA_B")))   # dotted: net slot lambdas
# Lanes of ckpt_*.csv and tx_*.csv (figures.c)
CKPT_LANES = ["model", "always", "oracle", "never"]   # data file order
CKPT_PANELS = ["model", "always", "never", "oracle"]  # panels, top to bottom
TX_LANES = ["oracle", "model", "held"]
CKPT_EV_CHECKPOINTS = (_downstream("CKPT_EV_NEEDED"), _downstream("CKPT_EV_USELESS"))
CKPT_EV_DONE = _downstream("CKPT_EV_DONE")
CKPT_SPANS = {_downstream("CKPT_SPAN_OFF"): ("off", OFF_ALPHA), _downstream("CKPT_SPAN_USEFUL"): ("useful", USEFUL_ALPHA),
              _downstream("CKPT_SPAN_LOST"): ("lost", LOST_ALPHA)}

SKILL_REFERENCE = "persistence"   # skill 0, not drawn

# Displayed names for data-file names (others unchanged)
DISPLAY_NAMES = {"model": "viscum"}


# ---------------- Style and output ----------------

def setup():
    """Apply the paper style to matplotlib."""
    plt.rcParams.update({
        "pgf.texsystem": TEXSYSTEM,
        "pgf.rcfonts": False,              # the document's font, not matplotlib's
        "pgf.preamble": PREAMBLE,
        "font.family": "serif",
        "font.size": FONT_SIZE_PT,
        "axes.labelsize": FONT_SIZE_PT,
        "axes.titlesize": FONT_SIZE_PT,
        "legend.fontsize": SMALL_FONT_SIZE_PT,
        "xtick.labelsize": SMALL_FONT_SIZE_PT,
        "ytick.labelsize": SMALL_FONT_SIZE_PT,
        "lines.linewidth": LINE_WIDTH_PT,
        "axes.linewidth": 0.5,
        "grid.linewidth": 0.4,
        "grid.alpha": 0.5,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "legend.frameon": False,
        "legend.handlelength": 1.5,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "savefig.dpi": RASTER_DPI,
    })


def figure(width=COLUMN_WIDTH_IN, ratio=GOLDEN, **kw):
    """Return plt.subplots(**kw) sized width (in) by ratio x width."""
    return plt.subplots(figsize=(width, width * ratio), **kw)


def save(fig, env, name):
    """Save fig as name.{pgf,pdf} in eval/out/<env>/paper/ (name may hold a subfolder)."""
    save_to(fig, os.path.join(environment.out_dir(env, OUT_SUB), name))


def save_to(fig, path):
    """Save fig as path.pgf and path.pdf, creating the folder."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for ext in ("pgf", "pdf"):
        fig.savefig(f"{path}.{ext}")
    plt.close(fig)


def with_rc(rc, draw, *args):
    """Call draw(*args) under matplotlib settings rc."""
    with plt.rc_context(rc):
        return draw(*args)


def announce(what):
    """Print the figure being generated."""
    print(f"figure {what}", flush=True)


def tt(name):
    """Return the displayed name in typewriter font, LaTeX-escaped."""
    shown = DISPLAY_NAMES.get(name, name)
    return r"\texttt{" + re.sub(r"([_%&#$])", r"\\\1", shown) + "}"


def regime_color(r):
    """Return regime r's colour (consistent across figures)."""
    return plt.get_cmap("tab20")(int(r) % 20)


# ---------------- Data ----------------

def read_blocks(path):
    """Parse a Gnuplot data file: blocks (split by two blank lines) of segments (split by one) as 2-D float arrays; # lines skipped."""
    with open(path) as f:
        text = f.read()
    blocks = []
    for chunk in re.split(r"\n[ \t]*\n[ \t]*\n", text):
        segments = []
        for seg in re.split(r"\n[ \t]*\n", chunk):
            rows = [[float(x) for x in line.split()] for line in seg.splitlines()
                    if line.strip() and not line.lstrip().startswith("#")]
            if rows:
                segments.append(np.array(rows))
        if segments or chunk.strip():
            blocks.append(segments)
    return blocks


def read_block(path, i):
    """Return block i of a Gnuplot data file, segments stacked."""
    return np.vstack(read_blocks(path)[i])


def read_table(path):
    """Read a whitespace table with a # header: {column: array, or list of str}."""
    with open(path) as f:
        header = f.readline().lstrip("#").split()
        rows = [line.split() for line in f if line.strip() and not line.startswith("#")]
    cols = {}
    for k, name in enumerate(header):
        values = [r[k] for r in rows]
        try:
            cols[name] = np.array([float(v) for v in values])
        except ValueError:
            cols[name] = values
    return cols


def source(env):
    """Return the environment name without its _N variant."""
    return re.sub(r"_\d+$", "", env)


def load_trace(env):
    """Return (t, p) as prepare reads it: WARMUP_TIME dropped, t from the first kept sample (s), p scaled by DEFAULT_SCALE (config_host.h)."""
    host = environment.read_defines(environment.CONFIG_HOST)
    scale = float(environment.define(host, "DEFAULT_SCALE", environment.CONFIG_HOST))
    warmup = float(environment.define(host, "WARMUP_TIME", environment.CONFIG_HOST))
    a = read_block(environment.trace_file(env), 0)
    a = a[a[:, 0] >= a[0, 0] + warmup]
    return a[:, 0] - a[0, 0], a[:, 1] * scale


def grid_skills(env):
    """Return (methods in metrics.csv order, {method: {"pl": %, "vs": %}}):
    whole-grid skills as in the prepare report."""
    d = os.path.join(environment.out_dir(env, "prepare"), "eval")
    metrics = read_table(os.path.join(d, "metrics.csv"))
    vs = read_table(os.path.join(d, "vs.csv"))
    names = metrics["method"]
    methods = list(dict.fromkeys(names))
    pl_sum = {m: sum(pl for n, pl in zip(names, metrics["pl"]) if n == m) for m in methods}
    vs_skill = dict(zip(vs["method"], vs["skill"]))
    return methods, {m: {"pl": 100.0 * (1.0 - pl_sum[m] / pl_sum[SKILL_REFERENCE]), "vs": vs_skill[m]} for m in methods}


def valid_rows(a):
    """Drop NaN rows (placeholders of empty blocks)."""
    return a[~np.isnan(a).any(axis=1)] if a.size else a


# ---------------- Prepare ----------------

def fig_regimes(env):
    """One panel per regime: training motifs and envelope, shared axes."""
    d = os.path.join(environment.out_dir(env, "prepare"), "training")
    announce("regimes")
    stats = read_table(os.path.join(d, "regime_stats.csv"))
    envelopes = read_blocks(os.path.join(d, "regime_envelopes.csv"))
    motifs = read_blocks(os.path.join(d, "regimes.csv"))
    n_reg = len(stats["regime"])
    n_rows = -(-n_reg // REGIME_COLS)

    fig, axes = plt.subplots(n_rows, REGIME_COLS, figsize=(TEXT_WIDTH_IN, REGIME_ROW_IN * n_rows),
                             sharex=True, sharey=True, squeeze=False)
    env_all = np.vstack([np.vstack(b) for b in envelopes])
    for i, ax in enumerate(axes.flat):
        if i >= n_reg:
            ax.set_visible(False)
            continue
        label = int(stats["regime"][i])
        color = regime_color(label)
        e = np.vstack(envelopes[i])
        for seg in motifs[i]:
            ax.plot(seg[:, 0], seg[:, 1], color="0.25", alpha=0.25, linewidth=0.3, rasterized=True)
        ax.fill_between(e[:, 0], e[:, 1], e[:, 2], color=color, alpha=0.25, linewidth=0)
        ax.plot(e[:, 0], e[:, 1], color=color)
        ax.plot(e[:, 0], e[:, 2], color=color)
        ax.set_title(rf"regime {label}: {int(stats['motifs'][i])} motifs, "
                     rf"{stats['median_duration'][i]:.2f}\,s, {100 * stats['time_share'][i]:.0f}\,\%",
                     fontsize=SMALL_FONT_SIZE_PT - 1, pad=2)
        ax.grid(True)
        if i // REGIME_COLS == n_rows - 1 or i + REGIME_COLS >= n_reg:
            ax.set_xlabel(r"Time from the motif start (s)")
        if i % REGIME_COLS == 0:
            ax.set_ylabel(r"$p - p_\text{start}$")
    y_lo, y_hi = env_all[:, 1].min(), env_all[:, 2].max()
    pad = 0.05 * (y_hi - y_lo)
    axes[0, 0].set_xlim(0.0, env_all[:, 0].max())
    axes[0, 0].set_ylim(y_lo - pad, y_hi + pad)
    fig.tight_layout(pad=0.2)
    save(fig, env, "regimes")


def fig_reconstruction(env):
    """Training trace tail with its motifs coloured by regime."""
    d = os.path.join(environment.out_dir(env, "prepare"), "training")
    announce("reconstruction")
    trace = read_block(os.path.join(d, "trace.csv"), 0)
    recon = read_blocks(os.path.join(d, "reconstruction.csv"))[0]
    t_end = trace[-1, 0]
    t0 = t_end - RECON_SPAN_S
    trace = trace[trace[:, 0] >= t0]

    fig, ax = figure()
    ax.plot(trace[:, 0] - t0, trace[:, 1], ".", color="0.6", markersize=1.0, label="trace")
    for seg in recon:
        if seg[-1, 0] < t0:
            continue
        ax.plot(seg[:, 0] - t0, seg[:, 1], color=regime_color(seg[0, 2]), linewidth=1.5)
    ax.set_xlim(0.0, RECON_SPAN_S)
    ax.set_xlabel(r"Time (s)")
    ax.set_ylabel(r"Power $p$")
    ax.grid(True)
    ax.legend(loc="upper right", markerscale=4)
    save(fig, env, "reconstruction")


def fig_snapshots(env):
    """One figure per snapshot: a stacked panel per method, shared axes."""
    d = os.path.join(environment.out_dir(env, "prepare"), "snapshots")
    index_path = os.path.join(d, "index.csv")
    with open(index_path) as f:
        header = f.readline().lstrip("#").split()
    methods = [h[len("score_"):] for h in header if h.startswith("score_")]
    n_m = len(methods)
    index = np.atleast_2d(read_block(index_path, 0))          # id t kind, then per-method scores, then VS
    traces = read_blocks(os.path.join(d, "trace.csv"))
    motifs = read_blocks(os.path.join(d, "motifs.csv"))
    fans = {}
    for m in methods:
        path = os.path.join(d, f"fan_{m}.csv")
        with open(path) as f:
            fan_head = f.readline().lstrip("#").split()
        fans[m] = read_blocks(path)
    cols = fan_head[1:]                                      # lo95 hi95 ...: widest first, then optional median
    masses = [h[2:] for h in cols[0::2] if h.startswith("lo")]
    bands = [masses.index(s) for s in SNAP_BANDS]            # indices in the fan files
    exact_median = "median" in cols
    if not exact_median:
        print("  no median in the fan files: center of the narrowest interval "
              f"({masses[-1]} %) drawn instead", flush=True)
    ref = methods.index(SKILL_REFERENCE)
    median_color = tuple(0.75 * c / 255 for c in FAN_DARK)

    def band_color(k):
        f = (k + 1) / (len(bands) + 1)                       # strictly between FAN_LIGHT and FAN_DARK
        return tuple((lo + (hi - lo) * f) / 255 for lo, hi in zip(FAN_LIGHT, FAN_DARK))

    def gain(score, reference):
        """Signed gain over the reference (%), LaTeX."""
        return f"{100.0 * (1.0 - score / reference):+.1f}".replace("-", "$-$") + r"\,\%"

    n_snaps = len(index)
    for i in range(n_snaps):
        kind = "worst" if index[i, 2] > 0.5 else "regular"
        announce(f"snapshots/snap_{i:03d} ({i + 1}/{n_snaps}, {kind})")
        tr = np.vstack(traces[i])
        tr = tr[tr[:, 0] >= -SNAP_PAST_S]
        fig, axes = plt.subplots(len(methods), 1, figsize=(COLUMN_WIDTH_IN, SNAP_PANEL_IN * len(methods) + 0.3),
                                 sharex=True, sharey=True)
        y_lo, y_hi = np.nanmin(tr[:, 1]), np.nanmax(tr[:, 1])
        for j, (ax, m) in enumerate(zip(axes, methods)):
            fan = np.vstack(fans[m][i])
            lo_w, hi_w = fan[:, 1 + 2 * bands[0]], fan[:, 2 + 2 * bands[0]]
            y_lo, y_hi = min(y_lo, np.nanmin(lo_w)), max(y_hi, np.nanmax(hi_w))
            for k, b in enumerate(bands):
                ax.fill_between(fan[:, 0], fan[:, 1 + 2 * b], fan[:, 2 + 2 * b], color=band_color(k), linewidth=0)
            median = (fan[:, 1 + cols.index("median")] if exact_median
                      else 0.5 * (fan[:, 2 * len(masses) - 1] + fan[:, 2 * len(masses)]))
            ax.plot(tr[:, 0], tr[:, 1], color="0.4", linewidth=0.6)
            ax.plot(fan[:, 0], median, color=median_color, linewidth=SNAP_MEDIAN_LW)
            if m == "model":                                 # only Viscum identifies regimes
                for seg in (motifs[i] if i < len(motifs) else []):
                    seg = seg[seg[:, 0] >= -SNAP_PAST_S]
                    if len(seg):
                        ax.plot(seg[:, 0], seg[:, 1], color=regime_color(seg[0, 2]), linewidth=1.5)
            ax.axvline(0.0, color="black", linewidth=0.5, linestyle=":")
            if j == ref:
                title = rf"{tt(m)}: reference of the gains"
            else:
                title = (rf"{tt(m)}: PL {gain(index[i, 3 + j], index[i, 3 + ref])}, "
                         rf"VS {gain(index[i, 3 + n_m + j], index[i, 3 + n_m + ref])}")
            ax.set_title(title, fontsize=SMALL_FONT_SIZE_PT, pad=2)
            ax.set_ylabel(r"$p$")
            ax.grid(True)
        pad = 0.05 * (y_hi - y_lo)
        axes[0].set_ylim(y_lo - pad, y_hi + pad)
        axes[0].set_xlim(-SNAP_PAST_S, tr[-1, 0])
        axes[-1].set_xlabel(r"$t - t_\text{now}$ (s)")
        handles = [Patch(color=band_color(k), label=rf"{SNAP_BANDS[k]}\,\%") for k in range(len(bands))]
        handles += [Line2D([], [], color=median_color, linewidth=SNAP_MEDIAN_LW,
                           label="median" if exact_median else "center"),
                    Line2D([], [], color="0.4", linewidth=0.6, label="trace")]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(handles), columnspacing=1.0)
        fig.tight_layout(pad=0.2, h_pad=0.6)
        save(fig, env, f"snapshots/snap_{i:03d}")


def fig_skill(env):
    """PL skill vs horizon per method, then whole-grid PL and VS skill bars."""
    announce("skill")
    metrics = read_table(os.path.join(environment.out_dir(env, "prepare"), "eval", "metrics.csv"))
    names = metrics["method"]
    all_methods, skills = grid_skills(env)
    methods = [m for m in all_methods if m != SKILL_REFERENCE]

    fig, (ax_h, ax_b) = figure(ratio=1.1, nrows=2, gridspec_kw={"height_ratios": [3, 2]})
    w = 0.8 / len(methods)
    for k, m in enumerate(methods):
        color = METHOD_COLORS[k % len(METHOD_COLORS)]
        sel = np.array([n == m for n in names])
        ax_h.plot(metrics["horizon"][sel], metrics["skill"][sel], "o-", color=color, markersize=2, label=tt(m))
        x = k - 0.5 * (len(methods) - 1)
        ax_b.bar([x * w, 1 + x * w], [skills[m]["pl"], skills[m]["vs"]],
                 width=w, color=color, alpha=0.8, linewidth=0)
    for ax in (ax_h, ax_b):
        ax.axhline(0.0, color="black", linewidth=0.5)
        ax.grid(True)
        ax.set_ylabel(r"Skill vs persistence (\%)")
    ax_h.set_xlim(0.0, None)
    ax_h.set_xlabel(r"Horizon (s)")
    ax_h.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(methods))
    ax_b.set_xticks([0, 1], ["PL (whole grid)", "VS"])
    ax_b.set_xlim(-0.5, 1.5)
    fig.tight_layout(pad=0.2)
    save(fig, env, "skill")


# ---------------- Tune ----------------

def fig_pareto(env):
    """tune.py results: pl vs cost, Pareto front, current configuration (no ranks: unreadable at this size)."""
    path = os.path.join(environment.out_dir(env, "tune"), "results.csv")
    announce("pareto")
    with open(path) as f:
        rows = list(csv.DictReader(f))
    pl_key = "pl" if "pl" in rows[0] else "pl_value"         # legacy column name
    cost = np.array([float(r["cost"]) for r in rows])
    pl = np.array([float(r[pl_key]) for r in rows])
    front = np.array([r["pareto"] == "1" for r in rows])
    current = np.array([r["current"] == "1" for r in rows])
    order = np.argsort(cost[front])

    fig, ax = figure()
    ax.plot(cost, pl, "o", color="0.75", markersize=1.5, label="configurations", rasterized=True)
    ax.plot(cost[front][order], pl[front][order], "o-", color=POLICY_COLORS["model"], markersize=3, label="Pareto front")
    ax.plot(cost[current], pl[current], "o", markerfacecolor="none", markeredgecolor=POLICY_COLORS["held"],
            markersize=7, markeredgewidth=1.0, label="current")
    ax.set_xlabel(r"Cost: CPU time per prediction ($\mu$s)")
    ax.set_ylabel(r"PL (normalised, mean over the horizons)")
    ax.grid(True)
    ax.legend(loc="upper right")
    save(fig, env, "pareto")


# ---------------- Downstream ----------------

def fig_ckpt(env):
    """One figure per checkpointing window: harvest, then stored energy per device with completed tasks, checkpoints and states (off, useful, lost)."""
    d = environment.out_dir(env, "downstream")
    index = np.atleast_2d(read_block(os.path.join(d, "ckpt_index.csv"), 0))
    energy = read_blocks(os.path.join(d, "ckpt_energy.csv"))
    events = read_blocks(os.path.join(d, "ckpt_events.csv"))
    spans = read_blocks(os.path.join(d, "ckpt_spans.csv"))
    n = len(index)
    for w in range(n):
        _, t_start, e_off, e_crit, e_on, e_max, aligned, ordered = index[w]
        announce(f"ckpt_{w:02d} ({w + 1}/{n}, t = {t_start:.1f} s{', aligned' if aligned > 0.5 else ''}"
                 f"{', ordered' if ordered > 0.5 else ''})")
        en = np.vstack(energy[w])
        ev = valid_rows(np.vstack(events[w]))
        sp = valid_rows(np.vstack(spans[w]))
        y_top = 1.05 * e_max
        thresholds = ((e_on, "on"), (e_crit, "critical"), (e_off, "off"))

        fig, axes = plt.subplots(1 + len(CKPT_PANELS), 1, figsize=(CKPT_WIDTH_IN, CKPT_HEIGHT_RATIO * COLUMN_WIDTH_IN), sharex=True,
                                 gridspec_kw={"height_ratios": [CKPT_HARVEST_RATIO] + [1.0] * len(CKPT_PANELS)})
        axes[0].plot(en[:, 0], en[:, 1], color="0.4")
        axes[0].set_ylabel(r"$P$ ($\mu$W)")
        axes[0].grid(True)
        for p, name in enumerate(CKPT_PANELS):
            l = CKPT_LANES.index(name)
            ax = axes[p + 1]
            for t0, t1, _, kind in sp[sp[:, 2] == l]:
                state, alpha = CKPT_SPANS[int(kind)]
                ax.axvspan(t0, t1, color=SPAN_COLORS[state], alpha=alpha, linewidth=0, zorder=0)
            for t in ev[(ev[:, 1] == l) & np.isin(ev[:, 2], CKPT_EV_CHECKPOINTS), 0]:
                ax.axvline(t, color="black", linewidth=0.6, zorder=3)   # above the stored energy
            ax.plot(en[:, 0], en[:, 2 + l], color=POLICY_COLORS[name] if name != "oracle" else "0.15", linewidth=1.2)
            done = ev[(ev[:, 1] == l) & (ev[:, 2] == CKPT_EV_DONE), 0]
            ax.plot(done, np.full(len(done), 0.04 * y_top), "s", color=TASK_DONE_COLOR, markersize=2.5, clip_on=False, zorder=4)
            for y, th in thresholds:
                ax.axhline(y, color=THRESHOLD_COLORS[th], linewidth=0.6, linestyle=":", zorder=0)
            ax.set_ylim(0.0, y_top)
            ax.text(0.01, 0.95, tt(name), transform=ax.transAxes, ha="left", va="top", fontsize=SMALL_FONT_SIZE_PT,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.8), zorder=5)
            ax.grid(True)
        axes[-1].set_xlim(en[0, 0], en[-1, 0])
        axes[-1].set_xlabel(r"$t - t_\text{start}$ (s)")
        handles = [Patch(color=SPAN_COLORS["useful"], alpha=USEFUL_ALPHA, label="useful"),
                   Patch(color=SPAN_COLORS["lost"], alpha=LOST_ALPHA, label="lost"),
                   Patch(color=SPAN_COLORS["off"], alpha=OFF_ALPHA, label="off"),
                   Line2D([], [], color="black", linewidth=0.6, label="checkpoint"),
                   Line2D([], [], marker="s", linestyle="none", color=TASK_DONE_COLOR, markersize=2.5, label="task done")]
        handles += [Line2D([], [], color=THRESHOLD_COLORS[th], linewidth=0.8, linestyle=":", label=rf"{CKPT_THRESHOLD_NAMES[th]} ({y:g}\,$\mu$J)")
                    for y, th in thresholds]
        # One energy label and legend for all device panels, centred via the middle panel
        mid = axes[1 + len(CKPT_PANELS) // 2]
        mid.set_ylabel(r"Stored energy $E$ ($\mu$J)")
        # The legend is taller than a panel: keep it out of the layout, reserve its width
        legend = fig.legend(handles=handles, loc="center left", borderaxespad=0.0)
        fig.canvas.draw()
        width = legend.get_window_extent().width / fig.bbox.width
        fig.tight_layout(pad=0.2, h_pad=0.4, rect=(0.0, 0.0, 1.0 - width - CKPT_LEGEND_SEP, 1.0))
        fig.align_ylabels(axes)
        top, bottom = axes[1].get_position().y1, axes[-1].get_position().y0
        box = mid.get_position()
        mid.yaxis.label.set_y(((top + bottom) / 2 - box.y0) / box.height)   # in mid's axes fraction
        legend.set_bbox_to_anchor((box.x1 + CKPT_LEGEND_SEP, (top + bottom) / 2), transform=fig.transFigure)
        save(fig, env, f"ckpt_{w:02d}")


def fig_tx(env):
    """One figure per transmission announcement: harvest with committed slots per lane (broken ones crossed), then stored energy per lane."""
    d = environment.out_dir(env, "downstream")
    index = np.atleast_2d(read_block(os.path.join(d, "tx_index.csv"), 0))
    traces = read_blocks(os.path.join(d, "tx_trace.csv"))
    slots = read_blocks(os.path.join(d, "tx_slots.csv"))
    colors = {"oracle": "black", "model": POLICY_COLORS["model"], "held": POLICY_COLORS["held"]}
    n = len(index)
    for k in range(n):
        t_ann, e_ann, e_off, e_on, e_max = index[k, 1:6]
        announce(f"tx_{k:02d} ({k + 1}/{n}, t = {t_ann:.1f} s, {e_ann:.0f} uJ stored)")
        tr = np.vstack(traces[k])
        sl = np.vstack(slots[k]) if slots[k] else np.empty((0, 5))   # start end lane outcome share
        sl = sl[~np.isnan(sl[:, :4]).any(axis=1)]                  # share is NaN except for the model
        y_hi = np.nanmax(tr[:, 1])

        def bar(l):
            return y_hi * (1.08 + 0.16 * l)

        fig, (ax_p, ax_e) = plt.subplots(2, 1, figsize=(COLUMN_WIDTH_IN, TX_HEIGHT_RATIO * COLUMN_WIDTH_IN), sharex=True,
                                         gridspec_kw={"height_ratios": [0.55, 0.45]})
        ax_p.plot(tr[:, 0], tr[:, 1], color="0.4", label="harvest")
        for l, name in enumerate(TX_LANES):
            mine = sl[sl[:, 2] == l]
            ax_p.hlines(np.full(len(mine), bar(l)), mine[:, 0], mine[:, 1], color=colors[name], linewidth=3,
                        label=tt(name))
            broken = mine[mine[:, 3] == 0]
            ax_p.plot((broken[:, 0] + broken[:, 1]) / 2, np.full(len(broken), bar(l)), "x", color="red",
                      markersize=5, markeredgewidth=1.2)
        ax_p.plot([], [], "x", color="red", markersize=5, markeredgewidth=1.2, label="broken")
        ax_p.set_ylim(0.0, 1.55 * y_hi)
        ax_p.set_ylabel(r"Harvest ($\mu$W)")
        ax_p.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))

        for l, name in enumerate(TX_LANES):
            ax_e.plot(tr[:, 0], tr[:, 2 + l], color=colors[name], linewidth=1.2,
                      linestyle="--" if name == "oracle" else "-", label=tt(name))
        ax_e.axhline(e_on, color="0.5", linewidth=0.8, linestyle="--", label=rf"restart ({e_on:g}\,$\mu$J)")
        ax_e.axhline(e_off, color="red", linewidth=1.0, label=rf"brown-out ({e_off:g}\,$\mu$J)")
        ax_e.set_ylim(0.0, 1.05 * e_max)
        ax_e.set_ylabel(r"Stored ($\mu$J)")
        ax_e.set_xlabel(r"$t - t_\text{announcement}$ (s)")
        ax_e.set_xlim(tr[0, 0], tr[-1, 0])
        ax_e.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
        for ax in (ax_p, ax_e):
            ax.axvline(0.0, color="black", linewidth=0.5, linestyle=":")
            ax.grid(True)
        fig.tight_layout(pad=0.2, h_pad=0.6)
        fig.align_ylabels([ax_p, ax_e])
        save(fig, env, f"tx_{k:02d}")


def fig_utility(env):
    """Utility U(lambda) = (served - lambda x broken) / oracle served (%) per policy, mean ± std; the lambda range where the model is best (oracle aside) is shaded."""
    path = os.path.join(environment.out_dir(env, "downstream"), "tx_utility.csv")
    announce("utility")
    blocks = read_blocks(path)
    curves = np.vstack(blocks[0])
    lo, hi = np.vstack(blocks[1])[0]                          # lo -1: never; hi -1: unbounded
    lam = curves[:, 0]
    x_max = lam[-1]

    fig, ax = figure()
    for p, name in enumerate(UTIL_POLICIES):
        mean, std = curves[:, 1 + 2 * p], curves[:, 2 + 2 * p]
        color = POLICY_COLORS[name]
        ax.fill_between(lam, mean - std, mean + std, color=color, alpha=BAND_ALPHA, linewidth=0)
        ax.plot(lam, mean, color=color, label=tt(name))
    ax.axhline(0.0, color="black", linewidth=0.5)
    for lam_marked in UTIL_MARKED_LAMBDAS:
        ax.axvline(lam_marked, color="0.4", linewidth=0.5, linestyle=":")
    if 0.0 <= lo < x_max:
        hi_shown = x_max if (hi < 0.0 or hi > x_max) else hi   # clipped to the curves
        ax.axvspan(lo, hi_shown, color=POLICY_COLORS["model"], alpha=SHADE_ALPHA, linewidth=0)
        for bound in (lo, hi_shown):
            if 0.0 < bound < x_max:                           # skip bounds on the axes frame
                ax.axvline(bound, color=POLICY_COLORS["model"], linewidth=SHADE_EDGE_LW, linestyle=SHADE_EDGE_STYLE)
    ax.set_xlim(0.0, x_max)
    ax.set_ylim(UTIL_Y_FLOOR, np.max(curves[:, 1::2]) + UTIL_Y_HEADROOM)
    ax.set_xlabel(r"Price of a broken promise $\lambda$ (served slots)")
    ax.set_ylabel(r"Utility $U(\lambda)$ (\%)")
    ax.grid(True)
    ax.legend(loc="lower left", ncol=2)
    save(fig, env, "utility")


# ---------------- Main ----------------

FIGURES = {
    "regimes": fig_regimes,
    "reconstruction": fig_reconstruction,
    "snapshots": fig_snapshots,
    "skill": fig_skill,
    "pareto": fig_pareto,
    "ckpt": lambda env: with_rc({"pgf.preamble": PAPER_PREAMBLE}, fig_ckpt, env),   # paper fonts: width-critical
    "tx": fig_tx,
    "utility": fig_utility,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--env", help="energy environment (default: the one of the last prepare export)")
    parser.add_argument("figures", nargs="*", choices=[[]] + list(FIGURES), metavar="FIGURE",
                        help=f"figures to generate ({', '.join(FIGURES)}; default: all)")
    args = parser.parse_args()
    env = args.env or environment.export_env()

    setup()
    for name in args.figures or FIGURES:
        try:
            FIGURES[name](env)
        except FileNotFoundError as e:
            print(f"figure {name} skipped: {e.filename} missing")
    print(f"figures in {environment.out_dir(env, OUT_SUB)}/")


if __name__ == "__main__":
    main()
