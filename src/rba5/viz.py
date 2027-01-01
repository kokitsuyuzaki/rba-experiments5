"""Figure style for RBA5.

Static, print-bound figures on a white surface, so the rules that apply are the
ones about form, color assignment and marks; there is no hover layer and the
axis plus direct labels stand in for a table view (every figure also ships its
source data under ``results/plot_data/``).

Colors are the validated default categorical order, used in slot order and
never cycled: blue, orange, aqua, yellow, magenta, green, violet, red.  The
order is the colorblind-safety mechanism, so series are assigned from slot 1
downwards and a figure that would need a ninth series is faceted instead.
Scatter and small-multiple panels, where every pair of series can end up side
by side, keep to the first three slots.

Series identity never rests on color alone: every series carries a direct label
or a distinct marker as well.
"""
from __future__ import annotations

import matplotlib as mpl

# categorical slots, light surface
SERIES = {
    "blue": "#257de0",
    "orange": "#f47230",
    "aqua": "#00b894",
    "yellow": "#f2a600",
    "magenta": "#ee7fac",
    "green": "#008a17",
    # Re-stepped from #6a4ce2, which measured OKLab dE 12.4 against the
    # blue at normal vision and 1.6 under deuteranopia: the two were one
    # colour for a deuteranope, and they carry "model" and
    # "retrieval or fold" in figures 3, 4 and 7.  This step is 34.9 and
    # 27.3.  scripts/figures/check_figure_colours.py re-measures it.
    "violet": "#3b2f99",
    "red": "#ec4647",
}
SLOTS = list(SERIES.values())

# chart chrome and ink
SURFACE = "#ffffff"
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

# single-hue sequential ramp (blue), light -> dark
SEQUENTIAL = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
# diverging poles with a neutral gray midpoint
DIVERGING = ("#1757ac", "#efefef", "#dc3c3d")

# roles used across the figures, so one method keeps one color everywhere
ROLE = {
    "model": SERIES["blue"],
    "transfer": SERIES["orange"],
    "fold": SERIES["aqua"],
    "retrieval_fold": SERIES["violet"],
    "control": INK_SECONDARY,
    "knn": SERIES["magenta"],
    "teacher": SERIES["green"],
}


def use_style() -> None:
    """Apply the house rcParams.  Call once per figure script."""
    mpl.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "axes.labelcolor": INK_SECONDARY,
        "axes.titlecolor": INK,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "grid.linestyle": "-",          # solid hairline; dashing reads as a threshold
        "xtick.color": INK_SECONDARY,
        "ytick.color": INK_SECONDARY,
        "xtick.labelcolor": INK_SECONDARY,
        "ytick.labelcolor": INK_SECONDARY,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "legend.frameon": False,
        "legend.fontsize": 7.5,
        "legend.labelcolor": INK,
        "lines.linewidth": 1.6,
        "lines.markersize": 4.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.dpi": 150,
    })


def label_at_end(ax, x, y, text, color, *, dx=0.1, dy=0.0, va="center", ha="left", size=7.5):
    """Direct label at a series' end, in the text ink rather than the series color.

    The mark beside it carries identity; coloring the words as well makes small
    text fail contrast on the lighter slots.
    """
    return ax.annotate(
        text, xy=(x, y), xytext=(x + dx, y + dy), color=INK, fontsize=size,
        va=va, ha=ha, annotation_clip=False,
        path_effects=None,
    )


def panel_letter(ax, letter: str, *, dx=-0.09, dy=1.06):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=10, fontweight="bold",
            color=INK, va="top", ha="left")


def n_annotation(ax, text: str):
    """Sample size, stated on the panel rather than only in the caption."""
    ax.text(0.99, 0.02, text, transform=ax.transAxes, fontsize=6.5,
            color=INK_SECONDARY, ha="right", va="bottom")
