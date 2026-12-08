#!/usr/bin/env python3
"""Overview figure of Viscum: the pipeline of the method on real data, as PGF + PDF preview.
Two bands chain thumbnails of real data through steps (bars labelled with step name and paper section):
  training (host): trace -> segmentation -> motifs -> clustering -> regimes -> exemplar selection -> exemplars -> transition learning -> n-grams;
  runtime (device): trace -> segmentation -> motifs, prefix -> regime identification -> history, candidates -> path sampling -> paths -> quantiles -> distribution -> decision bar.
Dashed arrows bring the trained model (exemplars, n-grams) to the runtime.
Reads eval/out/<env>/prepare/training/ and one snapshot of prepare/snapshots/.
N-grams, candidates and paths are recomputed here (illustration: the fan is the model's; paths follow its rules but not its Sobol draws).
Writes eval/out/common/overview.{pgf,pdf}.
Run from the project root:
    python3 eval/host/paper/overview.py [--env NAME] [--snapshot ID] [--seed N]
"""

import argparse
import os
import sys

import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper  # noqa: E402  (style, data readers, colours; sets the pgf backend)
from paper import plt, environment  # noqa: E402

# ---------------- Settings ----------------
FIG_HEIGHT_IN = 3.06        # width: paper.TEXT_WIDTH_IN

# Layout: x in figure fractions, y in inches from the bottom
THUMB_W = 0.113
COL_X = (0.022, 0.229, 0.437, 0.644, 0.851)  # thumbnail left edges
BAR_W = 0.0035                         # step bar width
BAND_X = (0.005, 0.995)
THUMB_H_IN = 0.672
TOP_Y_IN, BOT_Y_IN = 2.132, 0.62      # thumbnail bottoms: training, runtime
DEC_Y_IN = 0.18                        # decision bar centre
BAR_OVERHANG_IN = 0.042                # step bar overhang above and below
LABEL_GAP_IN = 0.042
LINE_H_IN = 0.106                      # label line height
MODEL_BUS_Y_IN = 1.502                 # dashed model line to the runtime
TRAIN_BAND_Y_IN = (1.62, 2.916)        # bottom, top
RUN_BAND_Y_IN = (0.028, 1.572)         # bottom, top
LABEL_FONT_PT = 6
JUNCTION_MS = 2.0                      # model-line junction marker
ARROW_COLOR = "0.15"

# Content of the thumbnails
SEG_SPAN_S = 3.0             # training trace tail shown (s)
IDENT_PAST_S = 2.0           # runtime history shown (s)
IDENT_FUTURE_S = 0.6         # shown after t_now in the first three runtime thumbnails (s)
PREFIX_MIN_S = 0.3           # default snapshot: shortest prefix (s)
CANDIDATES_SHOWN = 3         # most probable candidates drawn
PRED_PAST_S = 0.5            # history shown with paths/distribution (s)
PRED_HORIZON_S = 3.0         # s, <= SNAP_HORIZON_MAX
PRED_Y_HEADROOM = 1.15       # y top / max of fan, history, truth
PATHS_SHOWN = 4
PATH_STEP_S = 0.01
NGRAM_ROWS = 3               # snapshot context, then the most observed
NGRAM_ROW_H = 0.2           # fractions of the thumbnail
NGRAM_BAR_H = 0.13
NGRAM_BAR_X0 = 0.5          # contexts left, distributions right
NGRAM_LABEL_PROB = 0.2       # smaller segments are unlabelled
REGIMES_SHOWN = 3            # rows: the regimes with most members
MEMBERS_SHOWN = 40           # per regime, evenly subsampled
MEMBER_ALPHA = 0.3
MEMBER_GREY = "0.88"         # members behind exemplars
EXEMPLAR_LW = (0.3, 1.0)     # lightest, heaviest exemplar
ROW_PAD = 0.12               # fraction of row height
ROW_RANGE_PCT = (2.0, 98.0)  # member value percentiles spanning a row (clip outliers)
REGIME_LABEL_Y = 1.04        # fraction of thumbnail height
LABEL_MIN_S = 0.12           # shorter visible motifs are unlabelled (s)
DEFAULT_SEED = 7

# ---------------- Fixed constants ----------------
ENV_PARAMS = ("HIST_ORDER", "NGRAM_MIN_OBS", "PREFIX_SIGMA", "OFFSET_TAU", "MOTIF_MAX_DUR")
TMAX_EPS = 1e-3              # motif closed by T_max if duration >= MOTIF_MAX_DUR - TMAX_EPS
OUT_NAME = "overview"        # environment.COMMON_DIR/OUT_NAME.{pgf,pdf}
TRAIN_ARTIFACTS = ("Train trace", "Motifs", "Regimes", "Exemplars", r"$n$-grams")
TRAIN_STEPS = (("Offline", "segmentation"), ("Motif", "clustering"), ("Exemplar", "selection"), ("Transition", "learning"))
TRAIN_REFS = ("sec:motifs", "sec:regimes", "sec:exemplars", "sec:transitions")    # paper sections
RUN_ARTIFACTS = (("Test trace",), ("Motifs, prefix",), (r"History $h$,", "candidates"),
                 ("Paths",), ("Distribution",))
RUN_STEPS = (("Online", "segmentation"), ("Regime", "identification"), ("Path", "sampling"), ("Quantile", "computation"))
RUN_REFS = ("sec:runtime-seg", "sec:identification", "sec:prediction", "sec:distribution")
DEC_STEP = r"Decision (checkpointing, transmission\dots)"
BAND_TITLES = ("TRAINING (host, offline)", "RUNTIME (online)")

# Layout in figure fractions
THUMB_H = THUMB_H_IN / FIG_HEIGHT_IN
TOP_Y, BOT_Y, DEC_Y = TOP_Y_IN / FIG_HEIGHT_IN, BOT_Y_IN / FIG_HEIGHT_IN, DEC_Y_IN / FIG_HEIGHT_IN
BAR_OVERHANG = BAR_OVERHANG_IN / FIG_HEIGHT_IN
LABEL_GAP = LABEL_GAP_IN / FIG_HEIGHT_IN
LINE_H = LINE_H_IN / FIG_HEIGHT_IN
MODEL_BUS_Y = MODEL_BUS_Y_IN / FIG_HEIGHT_IN
TRAIN_BAND = (BAND_X[0], TRAIN_BAND_Y_IN[0] / FIG_HEIGHT_IN, BAND_X[1], TRAIN_BAND_Y_IN[1] / FIG_HEIGHT_IN)
RUN_BAND = (BAND_X[0], RUN_BAND_Y_IN[0] / FIG_HEIGHT_IN, BAND_X[1], RUN_BAND_Y_IN[1] / FIG_HEIGHT_IN)
BAR_W_Y = BAR_W * paper.TEXT_WIDTH_IN / FIG_HEIGHT_IN    # same thickness in inches as BAR_W


# ---------------- Data ----------------

def prefix_points():
    """Return VISCUM_PREFIX_POINTS (prefix points matched to exemplars)."""
    path = environment.VISCUM_CONFIG
    return int(environment.define(environment.read_defines(path), "VISCUM_PREFIX_POINTS", path))


def env_params(env):
    """Return {name: float} of ENV_PARAMS from env_<env>.h."""
    path = environment.env_header(env)
    defines = environment.read_defines(path)
    return {name: float(environment.define(defines, name, path)) for name in ENV_PARAMS}


class Training:
    """prepare's training data: trace, motifs (absolute, time order), regime members (relative shapes) and exemplar weights (0: not an exemplar)."""

    def __init__(self, env):
        d = os.path.join(environment.out_dir(env, "prepare"), "training")
        self.trace = paper.read_block(os.path.join(d, "trace.csv"), 0)
        self.motifs = paper.read_blocks(os.path.join(d, "reconstruction.csv"))[0]
        self.labels = np.array([int(m[0, 2]) for m in self.motifs])
        self.members = {}                                      # regime -> list of (tau, e) arrays
        self.weights = {}                                      # regime -> exemplar weight per member
        for block in paper.read_blocks(os.path.join(d, "regimes.csv")):
            if block:
                if block[0].shape[1] < 4:
                    sys.exit("regimes.csv has no exemplar weights: run prepare again")
                r = int(block[0][0, 2])
                self.members[r] = [seg[:, :2] for seg in block]
                self.weights[r] = np.array([seg[0, 3] for seg in block])
        self.exemplars = {r: [(e, w) for e, w in zip(self.members[r], self.weights[r]) if w > 0]
                          for r in self.members}               # regime -> list of (e, weight)
        self.mean = {r: np.mean(np.concatenate([m[:, 1] for m, l in zip(self.motifs, self.labels) if l == r]))
                     for r in self.members}                    # mu_r: mean power of regime r
        self.p_min, self.p_max = self.trace[:, 1].min(), self.trace[:, 1].max()


def ngram_counts(labels, order):
    """Return {history tuple (length 0..order): {next label: count}}."""
    counts = {}
    for i in range(len(labels)):
        for k in range(min(order, i) + 1):
            h = tuple(labels[i - k:i])
            nxt = counts.setdefault(h, {})
            nxt[labels[i]] = nxt.get(labels[i], 0) + 1
    return counts


def next_regime_dist(counts, history, order, min_obs):
    """Return (Pr(r | h), history used), backing off (Section 3.4) to the longest suffix seen >= min_obs times, else overall frequencies."""
    for k in range(min(order, len(history)), 0, -1):
        h = tuple(history[-k:])
        nxt = counts.get(h, {})
        if sum(nxt.values()) >= min_obs:
            break
    else:
        h = ()
    nxt = counts[h]
    total = sum(nxt.values())
    return {r: c / total for r, c in nxt.items()}, h


class Snapshot:
    """A prepare snapshot: trace, prefix, closed motifs (newest first), fan."""

    def __init__(self, env, sid):
        d = os.path.join(environment.out_dir(env, "prepare"), "snapshots")
        index = np.atleast_2d(paper.read_block(os.path.join(d, "index.csv"), 0))
        traces = paper.read_blocks(os.path.join(d, "trace.csv"))
        if sid is None:                                        # regular, long enough prefix, best ratio vs persistence
            def eligible(row):
                tau = -np.vstack(paper.read_blocks(os.path.join(d, "motifs.csv"))[int(row[0])][0])[0, 0]
                return row[2] < 0.5 and tau >= PREFIX_MIN_S
            rows = [row for row in index if eligible(row)] or list(index)
            sid = int(min(rows, key=lambda row: row[3] / row[4])[0])
        self.id = sid
        self.trace = np.vstack(traces[sid])
        segs = paper.read_blocks(os.path.join(d, "motifs.csv"))[sid]
        self.prefix = segs[0][:, :2]                           # (t, p), t in [-tau, 0]
        self.closed = segs[1:]                                 # newest first, (t, p, regime)
        self.history = [int(m[0, 2]) for m in reversed(self.closed)]
        self.fan = np.vstack(paper.read_blocks(os.path.join(d, "fan_model.csv"))[sid])
        with open(os.path.join(d, "fan_model.csv")) as f:
            self.masses = [h[2:] for h in f.readline().lstrip("#").split()[1::2]]
        past = self.trace[self.trace[:, 0] <= 0.0]
        self.p_now = past[-1, 1]
        self.tau = -self.prefix[0, 0]


# ---------------- Model rules (illustration) ----------------

def shape_at(e, t):
    """Interpolate shape e (tau, value) at t, held at its ends."""
    return np.interp(t, e[:, 0], e[:, 1])


def prefix_posterior(train, snap, prior):
    """Return candidates [(regime, e, pi)], most probable first: posterior of Eq. 3-4 with prior Pr(r | h) w_j / W_r."""
    tau = snap.tau
    t = np.linspace(0.0, tau, prefix_points())
    y = np.interp(t - tau, snap.prefix[:, 0], snap.prefix[:, 1])
    cands = []
    for r, pr in prior.items():
        exemplars = train.exemplars.get(r, [])
        w_total = sum(w for _, w in exemplars)
        for e, w in exemplars:
            if e[-1, 0] <= tau:
                continue
            d = np.mean(((y - y[0]) - (shape_at(e, t) - e[0, 1])) ** 2)
            cands.append((r, e, pr * w / w_total, d))
    if not cands:
        return []
    d_min = min(c[3] for c in cands)
    sigma = train.params["PREFIX_SIGMA"]
    w = np.array([rho * np.exp(-(d - d_min) / (2.0 * sigma ** 2)) for _, _, rho, d in cands])
    w /= w.sum()
    order = np.argsort(-w)
    return [(cands[i][0], cands[i][1], w[i]) for i in order]


def draw_exemplar(train, r, rng):
    """Return an exemplar of regime r drawn by weight."""
    w = np.array([w for _, w in train.exemplars[r]], dtype=float)
    return train.exemplars[r][rng.choice(len(w), p=w / w.sum())][0]


def sample_path(train, snap, counts, posterior, rng, horizon):
    """Return one sampled path (Section 3.6) as pieces (regime, t, p) up to horizon: chained/centred levels (Eq. 5-6), clamped; next motifs are exemplars drawn by weight."""
    tau_o = train.params["OFFSET_TAU"]
    order, min_obs = int(train.params["HIST_ORDER"]), train.params["NGRAM_MIN_OBS"]
    hist = list(snap.history)

    # Motif in progress from the posterior, then chain the next ones
    if posterior:
        k = rng.choice(len(posterior), p=[c[2] for c in posterior])
        r, e = posterior[k][0], posterior[k][1]
    else:
        r = rng.choice(list(train.exemplars))
        e = draw_exemplar(train, r, rng)
    t_in = snap.tau                                           # entry time within the motif
    b = snap.p_now - shape_at(e, t_in)
    s = 0.0                                                   # path time at motif entry
    pieces = []
    while s < horizon:
        hist.append(r)
        d = e[-1, 0]
        t = np.arange(s, min(s + d - t_in, horizon) + PATH_STEP_S / 2, PATH_STEP_S)
        tau_h = t_in + (t - s)
        e_mean = np.mean(shape_at(e, np.linspace(0.0, d, 64)))
        c = train.mean[r] - e_mean
        p = b + shape_at(e, tau_h) if tau_o <= 0.0 else c + shape_at(e, tau_h) + (b - c) * np.exp(-t / tau_o)
        pieces.append((r, t, np.clip(p, train.p_min, train.p_max)))
        # Next motif: regime from the n-grams, then an exemplar
        b = b + shape_at(e, d)
        s += d - t_in
        t_in = 0.0
        dist, _ = next_regime_dist(counts, hist, order, min_obs)
        r = rng.choice(list(dist), p=list(dist.values()))
        e = draw_exemplar(train, r, rng)
        b -= e[0, 1]
    return pieces



# ---------------- Diagram primitives (figure fractions) ----------------

def thumb(fig, x, y):
    """Return a tickless thumbnail axes."""
    ax = fig.add_axes([x, y, THUMB_W, THUMB_H])
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)
    return ax


def label(fig, x, y_top, lines, step=False):
    """Write centred label lines; step names italic and underlined."""
    for k, text in enumerate(lines):
        shown = r"\underline{\textit{" + text + "}}" if step else text
        fig.text(x, y_top - k * LINE_H, shown, ha="center", va="top", fontsize=LABEL_FONT_PT)


def arrow(fig, start, end, dashed=False):
    """Draw an arrow."""
    fig.add_artist(FancyArrowPatch(start, end, transform=fig.transFigure, arrowstyle="-|>", mutation_scale=6,
                                   linewidth=0.6, color=ARROW_COLOR, shrinkA=0, shrinkB=0,
                                   linestyle=(0, (3, 2)) if dashed else "-"))


def polyline(fig, xs, ys, dashed=False):
    """Draw a polyline."""
    fig.add_artist(plt.Line2D(xs, ys, transform=fig.transFigure, linewidth=0.6, color=ARROW_COLOR,
                              linestyle=(0, (3, 2)) if dashed else "-"))


def bar(fig, x, y0, y1):
    """Draw a vertical step bar."""
    fig.add_artist(Rectangle((x - BAR_W / 2, y0), BAR_W, y1 - y0, transform=fig.transFigure, facecolor="white",
                             edgecolor=ARROW_COLOR, linewidth=0.6))


def hbar(fig, x0, x1, y):
    """Draw a horizontal step bar."""
    fig.add_artist(Rectangle((x0, y - BAR_W_Y / 2), x1 - x0, BAR_W_Y, transform=fig.transFigure, facecolor="white",
                             edgecolor=ARROW_COLOR, linewidth=0.6))


def chain(fig, y, xs, steps, refs):
    """Draw arrow-bar-arrow between a row's thumbnails, with step name and section reference below; return the bar centres."""
    y_mid = y + THUMB_H / 2
    centres = []
    for (xa, xb), name, ref in zip(zip(xs[:-1], xs[1:]), steps, refs):
        xc = 0.5 * (xa + THUMB_W + xb)
        arrow(fig, (xa + THUMB_W, y_mid), (xc - BAR_W / 2, y_mid))
        bar(fig, xc, y - BAR_OVERHANG, y + THUMB_H + BAR_OVERHANG)
        arrow(fig, (xc + BAR_W / 2, y_mid), (xb, y_mid))
        label(fig, xc, y - BAR_OVERHANG - LABEL_GAP, name, step=True)
        label(fig, xc, y - BAR_OVERHANG - LABEL_GAP - len(name) * LINE_H, (r"(\S\ref{" + ref + "})",))
        centres.append(xc)
    return centres


def band(fig, box, color, title):
    """Draw a dotted band with its title."""
    x0, y0, x1, y1 = box
    fig.add_artist(Rectangle((x0, y0), x1 - x0, y1 - y0, transform=fig.transFigure, fill=False, edgecolor=color,
                             linewidth=0.9, linestyle=(0, (1, 1.5))))
    fig.text(x0 + 0.006, y0 + 0.012, title, ha="left", va="bottom", fontsize=paper.SMALL_FONT_SIZE_PT,
             color=color, weight="bold")


# ---------------- Thumbnails ----------------

def motif_labels(ax, m, t_lo, t_hi, shift):
    """Label motif m with its regime if enough is visible."""
    r = int(m[0, 2])
    a, b = max(m[0, 0], t_lo), min(m[-1, 0], t_hi)
    if b - a > LABEL_MIN_S:
        ax.text(0.5 * (a + b) - shift, REGIME_LABEL_Y, str(r), transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=paper.SMALL_FONT_SIZE_PT - 2, color=paper.regime_color(r))


def draw_motifs(ax, motifs, t_lo, t_hi, shift, coloured, t_max=None):
    """Draw motifs in [t_lo, t_hi] (shifted by -shift): dotted boundaries and closing peaks (segmentation), or coloured by regime with labels.
    Ends are drawn too: the last closed end starts the (absent) motif in progress."""
    bounds = set()
    for m in motifs:
        if m[-1, 0] < t_lo or m[0, 0] > t_hi:
            continue
        if coloured:
            ax.plot(m[:, 0] - shift, m[:, 1], color=paper.regime_color(m[0, 2]), linewidth=1.0)
            motif_labels(ax, m, t_lo, t_hi, shift)
        bounds.update(round(b, 6) for b in (m[0, 0], m[-1, 0]) if t_lo <= b <= t_hi)
    for b in bounds:
        ax.axvline(b - shift, color=paper.TRAIN_COLOR if not coloured else "0.4", linewidth=0.4, linestyle=(0, (1, 1)))
    for m in motifs:
        if m[-1, 0] < t_lo or m[0, 0] > t_hi:
            continue
        if not coloured and t_max is not None and m[-1, 0] - m[0, 0] < t_max - TMAX_EPS and m[-1, 0] <= t_hi:
            ax.plot(m[-1, 0] - shift, m[-1, 1], "v", color="black", markersize=2.0)


def thumb_ngrams(ax, counts, h_used, min_obs):
    """Draw rows h -> Pr(r | h) as stacked bars: h_used first, then the most observed same-length contexts kept (>= min_obs)."""
    k = max(len(h_used), 1)
    kept = [h for h in counts if len(h) == k and sum(counts[h].values()) >= min_obs and h != tuple(h_used)]
    kept.sort(key=lambda h: -sum(counts[h].values()))
    rows = ([tuple(h_used)] if h_used else []) + kept
    rows = rows[:NGRAM_ROWS]
    fs = LABEL_FONT_PT - 1
    ax.text(NGRAM_BAR_X0 / 2, 1.0 - NGRAM_ROW_H / 2, r"$h$", ha="center", va="center", fontsize=fs)
    ax.text(0.5 * (NGRAM_BAR_X0 + 1.0), 1.0 - NGRAM_ROW_H / 2, r"$\Pr(r \mid h)$", ha="center", va="center",
            fontsize=fs)
    for i, h in enumerate(rows):
        y = 1.0 - NGRAM_ROW_H * (i + 1.5)
        ax.text(NGRAM_BAR_X0 / 2, y, ",".join(str(r) for r in h), ha="center", va="center", fontsize=fs)
        total = sum(counts[h].values())
        x = NGRAM_BAR_X0 + 0.02
        width = 0.96 - x
        for r in sorted(counts[h]):
            p = counts[h][r] / total
            ax.add_patch(Rectangle((x, y - NGRAM_BAR_H / 2), p * width, NGRAM_BAR_H, facecolor=paper.regime_color(r),
                                   edgecolor="white", linewidth=0.3))
            if p >= NGRAM_LABEL_PROB:
                ax.text(x + p * width / 2, y, str(r), ha="center", va="center", fontsize=fs - 1)
            x += p * width
    ax.text(NGRAM_BAR_X0 / 2, 1.0 - NGRAM_ROW_H * (len(rows) + 1.3), r"$\vdots$", ha="center", va="center",
            fontsize=fs)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)


def thumb_regimes(ax, train, exemplars):
    """Draw the most frequent regimes, one row each with its own scale:
    members in regime colour, or grey members under weight-scaled exemplars (exemplars=True)."""
    shown = sorted(train.members, key=lambda r: -len(train.members[r]))[:REGIMES_SHOWN]
    row_h = 1.0 / (len(shown) + 0.5)                           # half a row for the ellipsis
    t_max = max(e[-1, 0] for r in shown for e in train.members[r])
    for i, r in enumerate(shown):
        members = train.members[r]
        keep = np.unique(np.linspace(0, len(members) - 1, min(MEMBERS_SHOWN, len(members))).astype(int))
        lo, hi = np.percentile(np.concatenate([e[:, 1] for e in members]), ROW_RANGE_PCT)
        y0 = 1.0 - (i + 1) * row_h + ROW_PAD * row_h
        scale = (1.0 - 2.0 * ROW_PAD) * row_h / max(hi - lo, 1e-9)
        y_of = lambda v: y0 + (np.clip(v, lo, hi) - lo) * scale
        color = paper.regime_color(r)
        for j in keep:
            e = members[j]
            ax.plot(e[:, 0], y_of(e[:, 1]), color=MEMBER_GREY if exemplars else color,
                    alpha=1.0 if exemplars else MEMBER_ALPHA, linewidth=0.3)
        if exemplars:
            w_max = max(w for _, w in train.exemplars[r])
            for e, w in sorted(train.exemplars[r], key=lambda x: x[1]):   # heaviest on top
                ax.plot(e[:, 0], y_of(e[:, 1]), color=color,
                        linewidth=EXEMPLAR_LW[0] + (EXEMPLAR_LW[1] - EXEMPLAR_LW[0]) * w / w_max)
        ax.text(-0.04 * t_max, y0 + 0.5 * (1.0 - 2.0 * ROW_PAD) * row_h, str(r), ha="right", va="center",
                fontsize=paper.SMALL_FONT_SIZE_PT - 2, color=color)
        if i > 0:
            ax.axhline(1.0 - i * row_h, color="0.6", linewidth=0.3, linestyle=(0, (1, 1)))
    ax.text(0.5 * t_max, 0.3 * row_h, r"$\vdots$", ha="center", va="center", fontsize=LABEL_FONT_PT - 1)
    ax.set_xlim(0.0, t_max)
    ax.set_ylim(0.0, 1.0)


def thumb_identification(ax, train, snap, posterior):
    """Draw the history motifs, the prefix and the top candidates."""
    draw_motifs(ax, snap.closed, -IDENT_PAST_S, 0.0, 0.0, coloured=True)
    y0 = snap.prefix[0, 1]
    for r, e, pi in posterior[:CANDIDATES_SHOWN]:
        ax.plot(e[:, 0] + snap.prefix[0, 0], np.clip(y0 + e[:, 1] - e[0, 1], train.p_min, train.p_max),
                color=paper.regime_color(r), linewidth=0.7, linestyle=(0, (2, 1.5)),
                alpha=0.35 + 0.65 * pi / posterior[0][2])
    ax.plot(snap.prefix[:, 0], snap.prefix[:, 1], color="black", linewidth=1.3)
    ax.text(0.5 * (snap.prefix[0, 0] + snap.prefix[-1, 0]), REGIME_LABEL_Y, r"$\mathcal{C}$",   # candidate set C, on the regime-label line
            transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=paper.SMALL_FONT_SIZE_PT - 2,
            color="black")
    ax.axvline(0.0, color="black", linewidth=0.5)
    ax.set_xlim(-IDENT_PAST_S, IDENT_FUTURE_S)


def thumb_prediction(ax, snap, paths, fan):
    """Draw the history, then the sampled paths or the fan with the truth."""
    past = snap.trace[(snap.trace[:, 0] >= -PRED_PAST_S) & (snap.trace[:, 0] <= 0.0)]
    fut = snap.trace[(snap.trace[:, 0] >= 0.0) & (snap.trace[:, 0] <= PRED_HORIZON_S)]
    f = snap.fan[snap.fan[:, 0] <= PRED_HORIZON_S + 1e-6]
    if fan:
        n_bands = len(snap.masses)
        for b in range(n_bands):
            frac = b / (n_bands - 1) if n_bands > 1 else 1.0
            color = tuple((lo + (hi - lo) * frac) / 255 for lo, hi in zip(paper.FAN_LIGHT, paper.FAN_DARK))
            ax.fill_between(f[:, 0], f[:, 1 + 2 * b], f[:, 2 + 2 * b], color=color, linewidth=0)
        ax.plot(fut[:, 0], fut[:, 1], color="black", linewidth=0.6, linestyle=(0, (3, 2)))
    else:
        for pieces in paths:
            for r, t, p in pieces:
                ax.plot(t, p, color=paper.regime_color(r), linewidth=0.6)
    ax.plot(past[:, 0], past[:, 1], color="0.4", linewidth=0.6)
    ax.axvline(0.0, color="black", linewidth=0.5)
    ax.set_xlim(-PRED_PAST_S, PRED_HORIZON_S)
    y_hi = max(np.nanmax(f[:, 2]), np.nanmax(fut[:, 1]), np.nanmax(past[:, 1]))
    ax.set_ylim(0.0, PRED_Y_HEADROOM * y_hi)


# ---------------- Figure ----------------

def overview(env, sid, seed):
    """Build and save the overview figure."""
    paper.announce(OUT_NAME)
    train = Training(env)
    train.params = env_params(env)
    snap = Snapshot(env, sid)
    rng = np.random.default_rng(seed)
    order, min_obs = int(train.params["HIST_ORDER"]), train.params["NGRAM_MIN_OBS"]
    counts = ngram_counts(list(train.labels), order)
    dist, h_used = next_regime_dist(counts, snap.history, order, min_obs)
    posterior = prefix_posterior(train, snap, dist)
    paths = [sample_path(train, snap, counts, posterior, rng, PRED_HORIZON_S) for _ in range(PATHS_SHOWN)]

    fig = plt.figure(figsize=(paper.TEXT_WIDTH_IN, FIG_HEIGHT_IN))
    band(fig, TRAIN_BAND, paper.TRAIN_COLOR, BAND_TITLES[0])
    band(fig, RUN_BAND, paper.RUNTIME_COLOR, BAND_TITLES[1])

    # Training row
    t_end = train.trace[-1, 0]
    t0 = t_end - SEG_SPAN_S
    tr = train.trace[train.trace[:, 0] >= t0]
    axes = [thumb(fig, x, TOP_Y) for x in COL_X]
    axes[0].plot(tr[:, 0] - t0, tr[:, 1], color=paper.TRACE_COLOR, linewidth=0.6)
    axes[1].plot(tr[:, 0] - t0, tr[:, 1], color="0.45", linewidth=0.6)
    draw_motifs(axes[1], train.motifs, t0, t_end, t0, coloured=False, t_max=train.params["MOTIF_MAX_DUR"])
    for ax in axes[:2]:
        ax.set_xlim(0.0, SEG_SPAN_S)
    thumb_regimes(axes[2], train, exemplars=False)
    thumb_regimes(axes[3], train, exemplars=True)
    thumb_ngrams(axes[4], counts, h_used, min_obs)
    for x, name in zip(COL_X, TRAIN_ARTIFACTS):
        label(fig, x + THUMB_W / 2, TOP_Y - LABEL_GAP, (name,))
    chain(fig, TOP_Y, COL_X, TRAIN_STEPS, TRAIN_REFS)

    # Runtime row
    past = snap.trace[(snap.trace[:, 0] >= -IDENT_PAST_S) & (snap.trace[:, 0] <= 0.0)]
    axes = [thumb(fig, x, BOT_Y) for x in COL_X]
    axes[0].plot(past[:, 0], past[:, 1], color=paper.TRACE_COLOR, linewidth=0.6)
    axes[1].plot(past[:, 0], past[:, 1], color="0.45", linewidth=0.6)
    draw_motifs(axes[1], snap.closed, -IDENT_PAST_S, 0.0, 0.0, coloured=False, t_max=train.params["MOTIF_MAX_DUR"])
    axes[1].axvline(snap.prefix[0, 0], color=paper.TRAIN_COLOR, linewidth=0.4, linestyle=(0, (1, 1)))
    axes[1].plot(snap.prefix[:, 0], snap.prefix[:, 1], color="black", linewidth=1.3)
    for ax in axes[:2]:
        ax.axvline(0.0, color="black", linewidth=0.5)
        ax.set_xlim(-IDENT_PAST_S, IDENT_FUTURE_S)              # aligned with identification
    axes[2].plot(past[:, 0], past[:, 1], color="0.75", linewidth=0.5)
    thumb_identification(axes[2], train, snap, posterior)
    thumb_prediction(axes[3], snap, paths, fan=False)
    thumb_prediction(axes[4], snap, paths, fan=True)
    axes[4].set_ylim(axes[3].get_ylim())
    for x, name in zip(COL_X, RUN_ARTIFACTS):
        label(fig, x + THUMB_W / 2, BOT_Y - LABEL_GAP, name)
    centres = chain(fig, BOT_Y, COL_X, RUN_STEPS, RUN_REFS)

    # Model (exemplars, n-grams) joined on one dashed line to identification and sampling
    bar_top = BOT_Y + THUMB_H + BAR_OVERHANG
    x_reg, x_ngr = COL_X[3] + 0.008, COL_X[4] + 0.008
    polyline(fig, [x_reg, x_reg], [TOP_Y, MODEL_BUS_Y], dashed=True)
    polyline(fig, [x_ngr, x_ngr], [TOP_Y, MODEL_BUS_Y], dashed=True)
    polyline(fig, [centres[1], x_ngr], [MODEL_BUS_Y, MODEL_BUS_Y], dashed=True)
    fig.add_artist(plt.Line2D([x_reg], [MODEL_BUS_Y], transform=fig.transFigure, marker="o",
                              markersize=JUNCTION_MS, color=ARROW_COLOR))
    for xc in centres[1:3]:
        arrow(fig, (xc, MODEL_BUS_Y), (xc, bar_top), dashed=True)

    # Decision bar, with an arrow from paths and distribution
    x0, x1 = COL_X[3], COL_X[4] + THUMB_W
    hbar(fig, x0, x1, DEC_Y)
    fig.text(0.5 * (x0 + x1), DEC_Y - BAR_W_Y / 2 - LABEL_GAP, r"\textbf{" + DEC_STEP + "}",
             ha="center", va="top", fontsize=LABEL_FONT_PT)
    for x in COL_X[3:]:
        xc = x + THUMB_W / 2
        arrow(fig, (xc, BOT_Y - 2 * LABEL_GAP - LINE_H), (xc, DEC_Y + BAR_W_Y / 2))

    print(f"snapshot {snap.id}, history {snap.history[-order:]}, n-gram context {list(h_used)}")
    paper.save_to(fig, os.path.join(environment.COMMON_DIR, OUT_NAME))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--env", help="energy environment (default: the one of the last prepare export)")
    parser.add_argument("--snapshot", type=int, help="snapshot id of index.csv (default: the regular snapshot "
                                                     "with a prefix of at least PREFIX_MIN_S, "
                                                     "where the model beats persistence most)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help=f"seed of the drawn paths (default: {DEFAULT_SEED})")
    args = parser.parse_args()
    env = args.env or environment.export_env()

    paper.setup()
    paper.plt.rcParams["savefig.bbox"] = "standard"          # keep the frame: the layout is absolute
    overview(env, args.snapshot, args.seed)
    print(f"figure in {environment.COMMON_DIR}/{OUT_NAME}.pdf")


if __name__ == "__main__":
    main()
