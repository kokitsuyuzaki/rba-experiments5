#!/usr/bin/env python3
"""Figure 7: where UFold's synthetic training data came from.

Three panels, each answering one question the augmentation raises.

(a) The route the information took, drawn as the flow it is: bpRNA-new test
    sequences are mutated, CONTRAfold labels the mutants, and the mutants
    become training data for the model that is then evaluated on the
    originals.  The reference structures never travel this route, which is
    why this is test-input exposure and pseudo-label transfer rather than
    direct label leakage; the figure keeps those two arrows distinct.

(b) How much of the test set the parents cover, and how many children each
    parent has.

(c) How far a child sits from its parent.  The Methods says 20-30% of
    positions are mutated; the released file says 5-10%, and the figure shows
    the released file.

Nothing here says the procedure was concealed: the paper states it.  The
figure measures its extent.  Writes results/plot_data/figure7_augmentation.tsv.
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from rba5.viz import (GRID, INK, INK_SECONDARY, SERIES, SURFACE,  # noqa: E402
                      panel_letter, use_style)

BOXES = [
    # (x, y, w, h, label, colour key) in axes coordinates
    (0.015, 0.65, 0.23, 0.30, "bpRNA-new\ntest set\n5,401 sequences", "blue"),
    (0.325, 0.65, 0.25, 0.30, "2,721 parents mutated\ninto 9,617 children", "orange"),
    (0.325, 0.08, 0.25, 0.26, "CONTRAfold labels\nthe children", "aqua"),
    (0.665, 0.65, 0.23, 0.30, "UFold\ntraining set", "violet"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--children",
                    default="results/tables/ufold_augmentation_child_identity.tsv")
    ap.add_argument("--summary",
                    default="results/tables/ufold_augmentation_summary.tsv")
    ap.add_argument("--out", default="results/figures/figure7_augmentation.pdf")
    ap.add_argument("--plot-data", default="results/plot_data/figure7_augmentation.tsv")
    args = ap.parse_args()

    ch = pd.read_csv(args.children, sep="\t")
    per_parent = ch.groupby("parent").size()
    out = pathlib.Path(args.plot_data)
    out.parent.mkdir(parents=True, exist_ok=True)
    ch.to_csv(out, sep="\t", index=False)

    use_style()
    fig = plt.figure(figsize=(10.2, 6.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0], hspace=0.40, wspace=0.26)

    # (a) the route
    ax = fig.add_subplot(gs[0, :])
    ax.set_xlim(0, 1); ax.set_ylim(-0.16, 1); ax.axis("off")
    for x, y, w, h, text, key in BOXES:
        ax.add_patch(mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
            facecolor=SURFACE, edgecolor=SERIES[key], linewidth=1.6))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=8.5, color=INK)

    def arrow(xy_from, xy_to, colour, style="-", rad=0.0):
        ax.annotate("", xy_to, xy_from,
                    arrowprops=dict(arrowstyle="-|>", color=colour, lw=1.5,
                                    linestyle=style, shrinkA=3, shrinkB=3,
                                    connectionstyle=f"arc3,rad={rad}"))

    mid = 0.80  # the row of boxes is centred here
    arrow((0.245, mid), (0.325, mid), SERIES["orange"])
    ax.text(0.285, mid + 0.07, "mutate", ha="center", fontsize=7.6,
            color=SERIES["orange"])
    arrow((0.575, mid), (0.665, mid), SERIES["violet"])
    ax.text(0.620, mid + 0.07, "train on", ha="center", fontsize=7.6,
            color=SERIES["violet"])
    arrow((0.450, 0.34), (0.450, 0.65), SERIES["aqua"])
    ax.text(0.465, 0.50, "pseudo-labels", ha="left", fontsize=7.6,
            color=SERIES["aqua"])

    # the loop that closes it, routed clear of the boxes: the model is
    # evaluated on the very sequences its training data was mutated from
    ax.annotate("", (0.130, 0.65), (0.780, -0.06),
                arrowprops=dict(arrowstyle="-|>", color=SERIES["violet"], lw=1.4,
                                shrinkA=4, shrinkB=4,
                                connectionstyle="angle,angleA=0,angleB=90,rad=12"))
    ax.text(0.455, -0.115, "evaluated on the original test sequences",
            ha="center", fontsize=7.8, color=SERIES["violet"])

    ax.text(0.915, mid,
            "the test sequences'\nnucleotides enter training;\ntheir reference structures\nnever do",
            ha="left", va="center", fontsize=7.4, color=INK_SECONDARY)
    panel_letter(ax, "a")

    # (b) coverage of the test set, and children per parent
    ax = fig.add_subplot(gs[1, 0])
    n_test, n_par = 5401, len(per_parent)
    ax.barh([0], [n_test], color=GRID, height=0.52)
    ax.barh([0], [n_par], color=SERIES["orange"], height=0.52)
    ax.text(n_par / 2, 0, f"{n_par:,} parents", ha="center", va="center",
            fontsize=8, color=SURFACE)
    ax.text(n_par + (n_test - n_par) / 2, 0, f"{n_test - n_par:,} not used",
            ha="center", va="center", fontsize=8, color=INK_SECONDARY)
    ax.set_yticks([]); ax.set_xlim(0, n_test)
    ax.set_xlabel("bpRNA-new test sequences")
    ax.set_title(f"{100 * n_par / n_test:.1f}% of the test set is a parent",
                 fontsize=9, loc="left", color=INK)
    panel_letter(ax, "b")

    # (c) how far a child sits from its parent
    ax = fig.add_subplot(gs[1, 1])
    ax.hist(100 * (1 - ch.identity), bins=24, color=SERIES["orange"],
            edgecolor=SURFACE, linewidth=0.5)
    med = 100 * (1 - ch.identity.median())
    ax.axvline(med, color=INK, lw=1.2)
    ax.annotate(f"median {med:.1f}%", (med, ax.get_ylim()[1] * 0.92),
                xytext=(6, 0), textcoords="offset points", fontsize=8, color=INK)
    ax.axvspan(20, 30, color=SERIES["blue"], alpha=0.14)
    ax.annotate("20–30%, as the\nMethods describes", (25, ax.get_ylim()[1] * 0.55),
                ha="center", fontsize=7.6, color=SERIES["blue"])
    ax.set_xlim(0, 32)
    ax.set_xlabel("positions differing from the parent (%)")
    ax.set_ylabel(f"children (n = {len(ch):,})")
    panel_letter(ax, "c")

    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight")
    print(f"wrote {args.out} and {out}")


if __name__ == "__main__":
    main()
