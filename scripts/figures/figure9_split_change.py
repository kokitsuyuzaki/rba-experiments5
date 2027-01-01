#!/usr/bin/env python3
"""Figure: the same RNAs, two splits.

ArchiveII's random 5-fold cross-validation and its leave-one-family-out
cross-validation test the *same* 3,864 RNAs.  Only the training sets differ,
so each method's two scores can be paired RNA by RNA, and the drop between
them is a paired quantity with a family cluster bootstrap interval.

Left: each method's score under the two splits, joined by a line.  The slope
is the method's sensitivity to how the split was drawn.

Right: the drop itself, with its interval, ordered.  The retrieval baseline
is at one extreme and the thermodynamic methods -- which never train, so
cannot be affected -- sit at zero by construction and are drawn as a reference
rather than as competitors.

What this figure does not say
-----------------------------
The two splits differ in training-set size as well as in family overlap: a
leave-one-family-out fold removes a whole family, which for the large families
is most of the data.  So the drop is the cost of moving a fixed test set from
one published split to the other, and not the causal effect of family sharing
on its own.  The caption says so, because a reader who takes it as a causal
estimate would overstate the case considerably.

Usage:
    python scripts/figures/figure9_split_change.py \
        --paired results/tables/split_change_paired.tsv \
        --out results/figures/figure9_split_change.pdf
"""
from __future__ import annotations

import argparse
import csv
import pathlib
import sys

import matplotlib.pyplot as plt

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from rba5 import viz  # noqa: E402

#: Methods that do not train, so their two scores are identical by
#: construction.  Drawn as a reference, never as a sixth competitor.
UNTRAINED = {"RNAfold", "RNAstructure", "LinearFold-C", "LinearFold-V",
             "LinearPartition-C", "LinearPartition-V", "IPknot", "ProbKnot"}

ROLE_OF = {
    "B1f": viz.ROLE["transfer"],
    "B1": viz.ROLE["transfer"],
    # A deep step of the transfer orange rather than the house red: red
    # against that orange measures OKLab dE 9.4 at normal vision and 3.2
    # under tritanopia, so the three baselines were not separable.
    # B_exact is a retrieval method, so staying in the transfer hue is the
    # honest grouping as well as the legible one.
    "B_exact": "#8c2f08",
}


def colour(method: str) -> str:
    if method in ROLE_OF:
        return ROLE_OF[method]
    if method in UNTRAINED:
        return viz.ROLE["fold"]
    return viz.ROLE["model"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paired", default="results/tables/split_change_paired.tsv")
    ap.add_argument("--out", default="results/figures/figure9_split_change.pdf")
    ap.add_argument("--out-data", default="results/plot_data/figure9_split_change.tsv")
    args = ap.parse_args()

    viz.use_style()
    with open(args.paired) as fh:
        rows = [r for r in csv.DictReader(fh, delimiter="\t")]
    for r in rows:
        r["random_cv_f1"] = float(r["random_cv_f1"])
        r["family_cv_f1"] = float(r["family_cv_f1"])
        r["drop"] = float(r["drop"])
        r["ci_low"] = float(r["ci_low"])
        r["ci_high"] = float(r["ci_high"])
    rows.sort(key=lambda r: -r["drop"])

    fig, (axl, axr) = plt.subplots(1, 2, figsize=(7.2, 3.1))

    # --- left: slope chart ------------------------------------------------
    for r in rows:
        c = colour(r["method"])
        axl.plot([0, 1], [r["random_cv_f1"], r["family_cv_f1"]], "-o",
                 color=c, ms=3.6, lw=1.4, zorder=3,
                 markeredgecolor="white", markeredgewidth=0.6)

    # Place the end labels at the methods' final scores, then push apart any
    # that would overlap.  Several methods land within a few hundredths of
    # each other at the family-split end, so without this the names print on
    # top of one another and the figure cannot be read.
    gap = 0.042
    ordered = sorted(rows, key=lambda r: r["family_cv_f1"])
    placed: list[float] = []
    for r in ordered:
        y = r["family_cv_f1"]
        if placed and y - placed[-1] < gap:
            y = placed[-1] + gap
        placed.append(y)
    for r, y in zip(ordered, placed):
        c = colour(r["method"])
        if abs(y - r["family_cv_f1"]) > 1e-9:
            axl.plot([1.0, 1.045], [r["family_cv_f1"], y], color=c, lw=0.6,
                     alpha=0.55, zorder=2)
        axl.text(1.055, y, r["method"], color=c, va="center", ha="left", fontsize=7)
    axl.set_xticks([0, 1], ["random\n5-fold CV", "leave-one-\nfamily-out CV"])
    axl.set_xlim(-0.08, 1.62)
    axl.set_ylim(0, 1.0)
    axl.set_ylabel("mean $F_1$ on the same 3,864 RNAs")
    axl.grid(axis="y", color=viz.GRID, zorder=0)
    axl.set_axisbelow(True)
    viz.panel_letter(axl, "a")

    # --- right: the paired drop, with intervals ---------------------------
    ypos = list(range(len(rows)))
    for y, r in zip(ypos, rows):
        c = colour(r["method"])
        axr.plot([r["ci_low"], r["ci_high"]], [y, y], color=c, lw=1.6,
                 solid_capstyle="round", zorder=3)
        axr.plot([r["drop"]], [y], "o", ms=4.6, color=c, zorder=4,
                 markeredgecolor="white", markeredgewidth=0.6)
    axr.axvline(0, color=viz.INK_SECONDARY, lw=0.8, zorder=2)
    axr.set_yticks(ypos, [r["method"] for r in rows])
    axr.invert_yaxis()
    axr.set_xlabel("drop in $F_1$ (random $-$ family split)")
    axr.grid(axis="x", color=viz.GRID, zorder=0)
    axr.set_axisbelow(True)
    # Below the axes, not inside them: placed inside it printed across the
    # lowest method's row.
    axr.text(0.0, -0.20, "paired per RNA; family cluster bootstrap, 10,000 resamples",
             transform=axr.transAxes, fontsize=6.2, color=viz.INK_SECONDARY)
    viz.panel_letter(axr, "b")

    fig.tight_layout()
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=200)

    od = pathlib.Path(args.out_data)
    od.parent.mkdir(parents=True, exist_ok=True)
    with open(od, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out} and {od}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
