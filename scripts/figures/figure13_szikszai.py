#!/usr/bin/env python3
"""Figure: one baseline, one dataset, two splitting rules, opposite verdicts.

Szikszai et al. 2022 argued that intra-family cross-validation does not
demonstrate generalization and inter-family does. This plots what happens
when the copy baseline is dropped into both of their protocols, on their
own splits, per family.

The point of the figure is that nothing changes between the two panels
except how the data was divided. Same RNAs, same baseline, same scoring.
Under k-fold the copy beats their model in eight of nine families; under
family-fold it is nowhere, and their model is doing work no retrieval can
do. A reader who takes only one thing from this project should be able to
take it from here.

The diagonal is drawn because it is the comparison: a family above it is
one where the baseline wins.

Usage:
    python scripts/figures/figure13_szikszai.py
"""
from __future__ import annotations

import pathlib
import sys

import matplotlib.pyplot as plt
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from rba5 import viz  # noqa: E402


def panel(ax, d, model_col, b1f_col, title, letter, limit, label_all=True):
    ax.plot([0, limit], [0, limit], color=viz.GRID, linewidth=1.2, zorder=1)
    ax.annotate("equal", (limit * 0.97, limit * 0.97), rotation=45,
                ha="right", va="bottom", fontsize=7, color=viz.INK_SECONDARY)
    sizes = 12 + 58 * (d.n_published / d.n_published.max()) ** 0.5
    ax.scatter(d[model_col], d[b1f_col], s=sizes, color=viz.SERIES["blue"],
               edgecolor="white", linewidth=1.2, zorder=3)
    # Five of the nine sit inside a box 0.10 wide and 0.07 tall in panel A,
    # so a constant offset prints names on top of each other. Labels are
    # spread away from the crowd -- downward for points in the upper half,
    # upward for the rest -- and clamped inside the axes, with a leader
    # line wherever a label ends up away from its point.
    #
    # Panel B is worse: seven inside 0.13 by 0.03, where no spread works
    # without the labels swamping the panel. There the separable one is
    # named and the rest given as a bracket. Every value is in the figure's
    # source data either way.
    rows = sorted(d.itertuples(), key=lambda r: getattr(r, b1f_col))
    gap = 0.042 * limit

    if label_all:
        # A label goes at its point's own height, on the right if that slot
        # is free and on the left if the right is taken, which is enough
        # for all but the tightest of the cluster; only what still
        # collides is stepped downward, and then it gets a leader line.
        right, left = [], []
        for r in sorted(rows, key=lambda r: -getattr(r, b1f_col)):
            x, y = getattr(r, model_col), getattr(r, b1f_col)
            name = (getattr(r, "family").replace(" RNA", "")
                    .replace(" rRNA", ""))
            if not any(abs(y - q) < gap for q in right):
                side, ly = "right", y
                right.append(ly)
            elif not any(abs(y - q) < gap for q in left):
                side, ly = "left", y
                left.append(ly)
            else:
                side, ly = "right", y
                while any(abs(ly - q) < gap for q in right):
                    ly -= gap * 0.6
                ly = max(ly, 0.02 * limit)
                right.append(ly)
            dx = 0.020 * limit if side == "right" else -0.020 * limit
            far = abs(ly - y) > gap * 0.5
            ax.annotate(
                name, xy=(x, y), xytext=(x + dx, ly), textcoords="data",
                fontsize=7, color=viz.INK_SECONDARY, va="center",
                ha="left" if side == "right" else "right",
                annotation_clip=False,
                arrowprops=dict(arrowstyle="-", color=viz.GRID,
                                linewidth=0.8, shrinkA=0, shrinkB=3)
                if far else None)
    else:
        r = rows[-1]
        ax.annotate((getattr(r, "family").replace(" RNA", "")
                     .replace(" rRNA", "")),
                    (getattr(r, model_col), getattr(r, b1f_col)),
                    xytext=(8, -3), textcoords="offset points",
                    fontsize=7, color=viz.INK_SECONDARY)
        rest = rows[:-1]
        ax.annotate(
            f"the other eight: model "
            f"{min(getattr(x, model_col) for x in rest):.2f}-"
            f"{max(getattr(x, model_col) for x in rest):.2f}, baseline "
            f"{min(getattr(x, b1f_col) for x in rest):.3f}-"
            f"{max(getattr(x, b1f_col) for x in rest):.3f}",
            (0.04, 0.10), xycoords="axes fraction", fontsize=7,
            color=viz.INK_SECONDARY)

    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    ax.set_xlabel("Szikszai et al.'s model, F1")
    ax.set_ylabel("1-NN structure transfer, F1")
    ax.set_title(title, loc="left", fontsize=10)
    viz.panel_letter(ax, letter)


def main() -> int:
    viz.use_style()
    d = pd.read_csv(ROOT / "results" / "tables" / "szikszai" /
                    "szikszai_table3_audit.tsv", sep="\t")

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 5.0))
    panel(axes[0], d, "published_kfold_f1", "b1f_kfold_f1",
          "Sequence-wise (k-fold)", "A", 1.05)
    panel(axes[1], d, "published_famfold_f1", "b1f_famfold_f1",
          "Leave-one-family-out", "B", 1.05, label_all=False)

    above = int((d.b1f_kfold_f1 > d.published_kfold_f1).sum())
    axes[0].annotate(f"baseline ahead in {above} of {len(d)} families",
                     (0.04, 0.95), xycoords="axes fraction", fontsize=8,
                     color=viz.INK)
    below = int((d.b1f_famfold_f1 < d.published_famfold_f1).sum())
    axes[1].annotate(f"baseline behind in {below} of {len(d)} families",
                     (0.04, 0.95), xycoords="axes fraction", fontsize=8,
                     color=viz.INK)
    axes[1].annotate("marker area tracks the number of test RNAs",
                     (0.04, 0.88), xycoords="axes fraction", fontsize=7,
                     color=viz.INK_SECONDARY)

    fig.tight_layout()
    out = ROOT / "results" / "figures" / "figure13_szikszai.pdf"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")
    d.to_csv(ROOT / "results" / "plot_data" / "figure13_szikszai.tsv",
             sep="\t", index=False)
    print(f"wrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
