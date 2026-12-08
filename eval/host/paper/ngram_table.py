#!/usr/bin/env python3
"""N-gram table figure: how the next-regime distribution is learnt and queried (synthetic labels, counts computed here; PGF + PDF preview).
(b) sits below the training band of (a), (c) below its test band:
  (a) regime sequences in two bands: training, with a window framing a history h_{-l:} and its next label r; test, ending with the history h_{-K:}, t_now and the regime to predict;
  (b) counts c(h_{-l:}, r), totals and Pr(r | h_{-l:}) for some histories; those seen fewer than c_min times are greyed and struck (not stored); the window's row is framed, its next-label count highlighted;
  (c) back-off: the unobserved current context is struck, an arrow goes to its longest observed suffix, whose distribution is a histogram.
Writes eval/out/common/ngram_table.{pgf,pdf}.
Run from the project root:
    python3 eval/host/paper/ngram_table.py
"""

import argparse
import os
import sys
from fractions import Fraction

from matplotlib.patches import FancyArrowPatch, Rectangle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper  # noqa: E402  (style, colours; sets the pgf backend)
from paper import plt, environment  # noqa: E402

# ---------------- Settings ----------------
# Synthetic example
TRAIN = (4, 2, 2, 8, 2, 8, 2, 8, 4, 4, 8)   # training regime labels
TEST = (8, 8, 2, 4, 2, 8)        # last ORDER labels: current context, unobserved in TRAIN
WINDOW = 5                       # TRAIN index of the history framed in (a)
ORDER = 3                        # hist_order
C_MIN = 2                        # histories seen fewer times are filtered
ROWS = ((2,), (8,), (2, 8), (8, 2), (4, 4), (8, 2, 8), (2, 2, 8))   # table rows, in order

# Layout (in, origin bottom left) on a LAYOUT_WIDTH_IN frame, scaled to paper.COLUMN_WIDTH_IN
LAYOUT_WIDTH_IN = 3.5
FIG_HEIGHT_IN = 2.72
TITLE_FONT_PT = 7
TEXT_FONT_PT = 6
NUMBER_FONT_PT = 6               # regime numbers in boxes
SEQ_BOX_IN = (0.135, 0.135)      # (a) box side: training, test
SEQ_STEP_IN = (0.165, 0.165)     # (a) box pitch: training, test
SEQ_X0_IN = (0.06, 2.14)         # (a) first box left edge: training, test
SEQ_Y_IN = 2.23                  # (a) box bottom
BAND_X_IN = ((0.02, 2.0), (2.06, 3.46))   # (a) band x extents: training, test
BAND_Y_IN = (2.07, 2.55)         # (a) band bottom, top
NOW_ARROW_IN = 0.1                # (a) t_now arrow length
WINDOW_PAD_IN = 0.03             # (a) frame margin (less between close boxes)
TOP_TITLE_Y_IN = 2.70            # (a) title top
MID_TITLE_Y_IN = 1.93            # (b), (c) title top
TABLE_COLS_IN = (0.22, 0.56, 0.75, 0.94, 1.15, 1.40, 1.60, 1.80)   # (b) centres: h, c(h, r) per r, c(h), Pr(r | h) per r
TABLE_HEAD_Y_IN = (1.74, 1.59)   # (b) header row centres
TABLE_ROW0_Y_IN = 1.39           # (b) first row centre
TABLE_ROW_H_IN = 0.15            # (b) row height
CELL_BOX_IN = 0.115              # (b), (c) small regime box side
NOTE_GAP_IN = 0.03               # (b) gap above the note
CTX_X_IN = 2.32                  # (c) context boxes left edge
CTX_BOX_IN = 0.15                # (c) context box side
CTX_Y_IN = (1.53, 1.15)          # (c) bottoms: current context, suffix used
HIST_X_IN = (2.42, 2.72, 3.02)   # (c) bar centres, one per regime
HIST_BAR_W_IN = 0.2              # (c) bar width
HIST_BASE_Y_IN = 0.24            # (c) histogram baseline
HIST_SCALE_IN = 0.8              # (c) bar height at probability 1
GREY = "0.62"                    # filtered histories
TRAIN_COLOR = paper.TRAIN_COLOR
NEXT_COLOR = paper.TRAIN_COLOR       # window's next label r and its count
TEST_COLOR = paper.RUNTIME_COLOR     # test band, current context
STRIKE_COLOR = paper.TRAIN_COLOR     # unobserved context strike
LINE_COLOR = "0.15"              # frames, arrows, rules

# ---------------- Fixed constants ----------------
OUT_NAME = "ngram_table"         # environment.COMMON_DIR/OUT_NAME.{pgf,pdf}
LABELS = sorted(set(TRAIN))      # column order
CONTEXT = TEST[-ORDER:]          # current context, (a) and (c)
HISTORY = TRAIN[WINDOW:WINDOW + ORDER]   # framed in (a) and (b)
NEXT = TRAIN[WINDOW + ORDER]
BAND_TITLES = ("TRAINING", "RUNTIME")
TITLES = ("(a) Sequences of regimes", "(b) Counts and probabilities", "(c) Prediction and back-off")


# ---------------- Counts ----------------

def ngram_counts(seq, order):
    """Return {history tuple (length 1..order): {next label: count}}."""
    counts = {}
    for i in range(1, len(seq)):
        for k in range(1, min(order, i) + 1):
            nxt = counts.setdefault(seq[i - k:i], {})
            nxt[seq[i]] = nxt.get(seq[i], 0) + 1
    return counts


def back_off(counts, context, c_min):
    """Return the longest suffix of context seen >= c_min times, else None."""
    for k in range(len(context), 0, -1):
        if sum(counts.get(context[-k:], {}).values()) >= c_min:
            return context[-k:]
    return None


# ---------------- Primitives (inches) ----------------

def text(ax, x, y, s, size=TEXT_FONT_PT, **kw):
    """Write s at (x, y)."""
    ax.text(x, y, s, fontsize=size, **kw)


def regime_box(ax, x, y, label, side, faded=False):
    """Draw a numbered box in the regime's colour (bottom left (x, y)); faded: light, grey number."""
    ax.add_patch(Rectangle((x, y), side, side, facecolor=paper.regime_color(label),
                           alpha=0.3 if faded else 1.0, edgecolor="none"))
    text(ax, x + side / 2, y + side / 2, f"${label}$", size=NUMBER_FONT_PT, ha="center", va="center",
         color=GREY if faded else "white", weight="bold")


def boxes(ax, x_centre, y_centre, labels, side, step, faded=False):
    """Draw centred label boxes; return the group's left and right edges."""
    x0 = x_centre - (len(labels) * step - (step - side)) / 2
    for k, label in enumerate(labels):
        regime_box(ax, x0 + k * step, y_centre - side / 2, label, side, faded)
    return x0, x0 + len(labels) * step - (step - side)


def frame(ax, x0, y0, x1, y1, dashed=False, color=LINE_COLOR, lw=0.7):
    """Draw a rectangle frame."""
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=color, linewidth=lw,
                           linestyle=(0, (2, 1.5)) if dashed else "-"))


def arrow(ax, start, end, color=LINE_COLOR):
    """Draw an arrow."""
    ax.add_artist(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=6, linewidth=0.6, color=color,
                                  shrinkA=0, shrinkB=0))


def fraction(p):
    """Return p as a LaTeX fraction (integers as is)."""
    f = Fraction(p).limit_denominator(100)
    return f"${f.numerator}$" if f.denominator == 1 else rf"$\tfrac{{{f.numerator}}}{{{f.denominator}}}$"


# ---------------- Panels ----------------

def band(ax, k, color, title):
    """Draw dotted band k of (a) with its title."""
    (x0, x1), (y0, y1) = BAND_X_IN[k], BAND_Y_IN
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=color, linewidth=0.9,
                           linestyle=(0, (1, 1.5))))
    text(ax, x0 + 0.04, y1 - 0.03, title, size=TEXT_FONT_PT, ha="left", va="top", color=color, weight="bold")


def panel_sequence(ax):
    """Draw (a): training with the window and next label; test with the current context and the regime to predict."""
    text(ax, 0.0, TOP_TITLE_Y_IN, TITLES[0], size=TITLE_FONT_PT, ha="left", va="top")
    pad, y = WINDOW_PAD_IN, SEQ_Y_IN

    # Training: frame the history and its next label, arrow for the slide
    side = SEQ_BOX_IN[0]
    x_of = lambda k: SEQ_X0_IN[0] + k * SEQ_STEP_IN[0]      # left edge of box k
    band(ax, 0, TRAIN_COLOR, BAND_TITLES[0])
    for k, label in enumerate(TRAIN):
        regime_box(ax, x_of(k), y, label, side)
    y0, y1 = y - pad, y + side + pad
    pad_x = min(pad, (SEQ_STEP_IN[0] - side) / 2 - 0.004)   # keep frames apart
    hx0, hx1 = x_of(WINDOW) - pad_x, x_of(WINDOW + ORDER - 1) + side + pad_x
    nx0, nx1 = x_of(WINDOW + ORDER) - pad_x, x_of(WINDOW + ORDER) + side + pad_x
    frame(ax, hx0, y0, hx1, y1, lw=0.9)
    frame(ax, nx0, y0, nx1, y1, color=NEXT_COLOR, lw=0.9)
    text(ax, 0.5 * (hx0 + hx1) - 0.04, y0 - 0.03, r"history $h_{-\ell:}$", ha="center", va="top")
    text(ax, nx0 + 0.05, y0 - 0.03, "next regime", ha="left", va="top", color=NEXT_COLOR)
    arrow(ax, (hx0, y1 + 0.06), (nx1, y1 + 0.06))

    # Test: frame the current context before the regime to predict
    side = SEQ_BOX_IN[1]
    x_of = lambda k: SEQ_X0_IN[1] + k * SEQ_STEP_IN[1]
    band(ax, 1, TEST_COLOR, BAND_TITLES[1])
    for k, label in enumerate(TEST):
        regime_box(ax, x_of(k), y, label, side)
    n = len(TEST)
    frame(ax, x_of(n), y, x_of(n) + side, y + side, dashed=True, color=GREY, lw=0.6)
    text(ax, x_of(n) + side / 2, y + side / 2, "?", ha="center", va="center")
    y0, y1 = y - pad, y + side + pad
    cx0, cx1 = x_of(n - ORDER) - pad, x_of(n - 1) + side + pad
    frame(ax, cx0, y0, cx1, y1, color=TEST_COLOR, lw=0.9)
    text(ax, 0.5 * (cx0 + cx1), y0 - 0.03, "history $h_{-K:}$", ha="center", va="top", color=TEST_COLOR)

    # t_now between context and regime to predict
    x_now = x_of(n) - (SEQ_STEP_IN[1] - side) / 2
    arrow(ax, (x_now, y1 + NOW_ARROW_IN), (x_now, y1 + 0.01))
    text(ax, x_now + 0.03, y1 + NOW_ARROW_IN, r"$t_\text{now}$", ha="left", va="center")


def panel_table(ax, counts):
    """Draw (b): counts, totals, probabilities of ROWS; rows under C_MIN struck, the window's history framed."""
    cols = TABLE_COLS_IN
    text(ax, 0.0, MID_TITLE_Y_IN, TITLES[1], size=TITLE_FONT_PT, ha="left", va="top")
    y_group, y_head = TABLE_HEAD_Y_IN
    text(ax, cols[2], y_group, r"count $c(h_{-\ell:}, r)$", ha="center", va="center")
    text(ax, cols[6], y_group, r"$\Pr(r \mid h_{-\ell:})$", ha="center", va="center")
    text(ax, cols[0], y_head, r"$h_{-\ell:}$", ha="center", va="center")
    text(ax, cols[4], y_head, "total", ha="center", va="center")
    for k, label in enumerate(LABELS):
        for c in (cols[1 + k], cols[5 + k]):
            boxes(ax, c, y_head, (label,), CELL_BOX_IN, CELL_BOX_IN)
    y_rule = y_head - 0.1
    ax.plot([0.04, cols[-1] + 0.16], [y_rule, y_rule], color=LINE_COLOR, linewidth=0.5)
    ax.plot([cols[4] + 0.12] * 2, [y_rule, TABLE_ROW0_Y_IN - (len(ROWS) - 0.5) * TABLE_ROW_H_IN],
            color=LINE_COLOR, linewidth=0.3)

    for i, h in enumerate(ROWS):
        y = TABLE_ROW0_Y_IN - i * TABLE_ROW_H_IN
        nxt = counts.get(h, {})
        total = sum(nxt.values())
        kept = total >= C_MIN
        color = "black" if kept else GREY
        x0, _ = boxes(ax, cols[0], y, h, CELL_BOX_IN, CELL_BOX_IN + 0.01, faded=not kept)
        for k, label in enumerate(LABELS):
            shown = NEXT_COLOR if h == HISTORY and label == NEXT else color
            text(ax, cols[1 + k], y, f"${nxt.get(label, 0)}$", ha="center", va="center", color=shown)
            if kept:
                text(ax, cols[5 + k], y, fraction(nxt.get(label, 0) / total), ha="center", va="center")
        text(ax, cols[4], y, f"${total}$", ha="center", va="center", color=color)
        if not kept:
            ax.plot([x0 - 0.03, cols[4] + 0.08], [y, y], color=GREY, linewidth=0.6)
            text(ax, cols[6], y, "filtered", ha="center", va="center", color=GREY, style="italic")
        if h == HISTORY:
            frame(ax, 0.04, y - TABLE_ROW_H_IN / 2 + 0.01, cols[-1] + 0.16, y + TABLE_ROW_H_IN / 2 - 0.01,
                  lw=0.9)
    y_last = TABLE_ROW0_Y_IN - (len(ROWS) - 1) * TABLE_ROW_H_IN
    text(ax, 0.04, y_last - TABLE_ROW_H_IN / 2 - NOTE_GAP_IN,
         rf"gray, struck: total $< c_{{\min}} = {C_MIN}$ (not stored)",
         ha="left", va="top", color=GREY)


def panel_backoff(ax, counts):
    """Draw (c): struck context, back-off arrow, suffix histogram."""
    text(ax, BAND_X_IN[1][0], MID_TITLE_Y_IN, TITLES[2], size=TITLE_FONT_PT, ha="left", va="top")
    used = back_off(counts, CONTEXT, C_MIN)
    step = CTX_BOX_IN + 0.01
    x_of = lambda k: CTX_X_IN + k * step                    # left edge of CONTEXT label k

    # Current context: never observed, struck
    y0 = CTX_Y_IN[0]
    for k, label in enumerate(CONTEXT):
        regime_box(ax, x_of(k), y0, label, CTX_BOX_IN)
    x_right = x_of(len(CONTEXT) - 1) + CTX_BOX_IN
    ax.plot([x_of(0) - 0.03, x_right + 0.03], [y0 - 0.02, y0 + CTX_BOX_IN + 0.02], color=STRIKE_COLOR,
            linewidth=1.0)
    text(ax, x_of(0) - 0.04, y0 + CTX_BOX_IN / 2, rf"$h_{{-{len(CONTEXT)}:}}$", ha="right", va="center")
    n_ctx = sum(counts.get(CONTEXT, {}).values())
    text(ax, x_right + 0.06, y0 + CTX_BOX_IN / 2, rf"total ${n_ctx}$", ha="left", va="center",
         color=STRIKE_COLOR)

    # Suffix used, aligned under its labels
    y1 = CTX_Y_IN[1]
    shift = len(CONTEXT) - len(used)
    for k, label in enumerate(used):
        regime_box(ax, x_of(shift + k), y1, label, CTX_BOX_IN)
    text(ax, x_of(shift) - 0.04, y1 + CTX_BOX_IN / 2, rf"$h_{{-{len(used)}:}}$", ha="right", va="center")
    n_used = sum(counts[used].values())
    text(ax, x_right + 0.06, y1 + CTX_BOX_IN / 2, rf"total ${n_used}$", ha="left", va="center")
    xa = x_of(shift) + 0.5 * (len(used) * step - 0.01)
    arrow(ax, (xa, y0 - 0.04), (xa, y1 + CTX_BOX_IN + 0.03))
    text(ax, x_of(0) + CTX_BOX_IN / 2, 0.5 * (y0 + y1 + CTX_BOX_IN), "back-off", ha="center", va="center",
         style="italic")

    # Histogram of Pr(r | used)
    nxt = counts[used]
    total = sum(nxt.values())
    text(ax, HIST_X_IN[1], y1 - 0.08, rf"$\Pr(r \mid h_{{-{len(used)}:}} = ({', '.join(map(str, used))}))$", ha="center", va="top")
    base = HIST_BASE_Y_IN
    for x, label in zip(HIST_X_IN, LABELS):
        p = nxt.get(label, 0) / total
        if p > 0:
            ax.add_patch(Rectangle((x - HIST_BAR_W_IN / 2, base), HIST_BAR_W_IN, p * HIST_SCALE_IN,
                                   facecolor=paper.regime_color(label), edgecolor="none"))
        text(ax, x, base + p * HIST_SCALE_IN + 0.02, fraction(p), ha="center", va="bottom")
        regime_box(ax, x - CELL_BOX_IN / 2, base - 0.04 - CELL_BOX_IN, label, CELL_BOX_IN)
    ax.plot([HIST_X_IN[0] - 0.17, HIST_X_IN[-1] + 0.17], [base, base], color=LINE_COLOR, linewidth=0.5)


# ---------------- Figure ----------------

def figure_ngram_table():
    """Draw and save the three panels."""
    paper.announce(OUT_NAME)
    counts = ngram_counts(TRAIN, ORDER)
    if CONTEXT in counts or back_off(counts, CONTEXT, C_MIN) is None:
        sys.exit(f"the current context {CONTEXT} must be unobserved in TRAIN and have an observed suffix")
    if HISTORY not in ROWS:
        sys.exit(f"the history {HISTORY} of the window must be in ROWS")
    scale = paper.COLUMN_WIDTH_IN / LAYOUT_WIDTH_IN          # shrink the layout to the column
    fig = plt.figure(figsize=(paper.COLUMN_WIDTH_IN, FIG_HEIGHT_IN * scale))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_axis_off()
    ax.set_xlim(0.0, LAYOUT_WIDTH_IN)
    ax.set_ylim(0.0, FIG_HEIGHT_IN)
    panel_sequence(ax)
    panel_table(ax, counts)
    panel_backoff(ax, counts)
    paper.save_to(fig, os.path.join(environment.COMMON_DIR, OUT_NAME))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args()
    paper.setup()
    paper.plt.rcParams["savefig.bbox"] = "standard"          # keep the frame: the layout is absolute
    figure_ngram_table()
    print(f"figure in {environment.COMMON_DIR}/{OUT_NAME}.pdf")


if __name__ == "__main__":
    main()
