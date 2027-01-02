#!/usr/bin/env python3
"""Figure: the test set cut into disjoint identity bands.

Figure 11 plots binned curves; this plots the partition of round 5 §7, where
the exact-match RNAs are split by whether the two annotations of the same
sequence agree, and every other RNA sits in exactly one identity band.  The
bands add up to the test set, so the panel can carry its counts honestly.

Three things the figure is meant to make visible at a glance.

Panel A: the baseline's score falls monotonically down the bands while
RNAfold's barely moves.  RNAfold has no training set, so its flatness is the
control --- it says the bands are sorting RNAs by relatedness rather than by
difficulty, until the bottom band where it falls too and the confound
becomes real.

Panel B: the ordering inverts in the bottom band.  Above 0.60 identity the
copy wins; below it every learned method is ahead of it.

Panel C: where an identical sequence appears on both sides of the split
under two different reference structures, the two annotations agree with
each other only to F1 0.84.  That is not a method's error; it is the ceiling
any method is scored against on those RNAs.

Usage:
    python scripts/figures/figure12_bands.py
"""
from __future__ import annotations

import pathlib
import sys

import matplotlib.pyplot as plt
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from rba5 import viz  # noqa: E402

BANDS = ["exact_same_structure", "exact_diff_structure", "id_90_100",
         "id_80_90", "id_70_80", "id_60_70", "id_below_60"]
LABELS = ["identical\nsame pairs", "identical\ndiffering pairs", "0.90-1.00",
          "0.80-0.90", "0.70-0.80", "0.60-0.70", "below 0.60"]
SETTING = "sincfold_ArchiveII_seqwise"
METHODS = ["B1f", "sincFold", "UFold", "MXfold2", "RNAfold"]
COLOURS = {"B1f": viz.SERIES["blue"], "sincFold": viz.SERIES["orange"],
           "UFold": viz.SERIES["aqua"], "MXfold2": viz.SERIES["violet"],
           "RNAfold": viz.SERIES["green"]}


def main() -> int:
    viz.use_style()
    bands = pd.read_csv(ROOT / "results" / "tables" / "bands" /
                        "identity_bands.tsv", sep="\t")
    conflicts = pd.read_csv(ROOT / "results" / "tables" / "bands" /
                            "annotation_conflicts.tsv", sep="\t")
    d = bands[bands.setting == SETTING]
    wide = d.pivot_table(index="band", columns="method", values="mean_f1")
    counts = d.groupby("band").n.max()
    present = [b for b in BANDS if b in wide.index]
    labels = [LABELS[BANDS.index(b)] for b in present]
    x = range(len(present))

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3),
                             gridspec_kw={"width_ratios": [1.5, 1.0, 0.9]})

    ax = axes[0]
    for m in METHODS:
        if m not in wide.columns:
            continue
        ax.plot(x, [wide[m].get(b) for b in present], marker="o", markersize=6,
                linewidth=2, color=COLOURS[m], label=m, zorder=3)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("mean F1")
    ax.set_xlabel("closest training relative, by sequence identity")
    ax.set_ylim(0.35, 1.04)
    # Five series, and in the bottom band their ends sit within 0.07 of each
    # other, so a direct label at the end would overlap: a legend carries
    # identity instead, and the marks beside the names do the colour work.
    ax.legend(loc="lower left", fontsize=8, frameon=False, ncol=2)
    viz.panel_letter(ax, "A")
    ax.set_title("Each band, scored on its own RNAs", loc="left", fontsize=10)
    for xi, b in zip(x, present):
        ax.annotate(f"n={counts[b]}", (xi, 1.01), ha="center", fontsize=7,
                    color=viz.INK_SECONDARY)

    ax = axes[1]
    bottom = wide.loc["id_below_60"].dropna().sort_values()
    bars = [m for m in bottom.index if m in COLOURS]
    ax.barh(range(len(bars)), [bottom[m] for m in bars], height=0.6,
            color=[COLOURS[m] for m in bars], zorder=3)
    ax.set_yticks(range(len(bars)))
    ax.set_yticklabels(bars, fontsize=9)
    ax.set_xlabel("mean F1")
    ax.set_xlim(0, 0.62)
    for i, m in enumerate(bars):
        ax.annotate(f"{bottom[m]:.3f}", (bottom[m] + 0.012, i),
                    va="center", fontsize=8, color=viz.INK)
    viz.panel_letter(ax, "B")
    ax.set_title(f"Below 0.60 identity (n={counts['id_below_60']})",
                 loc="left", fontsize=10)

    ax = axes[2]
    vals = conflicts.f1_between_annotations
    # A one-series histogram encodes magnitude, not identity, so it takes a
    # step from the sequential ramp rather than a categorical slot -- which
    # also keeps it out of the categorical pairlist the validator walks.
    ax.hist(vals, bins=12, color=viz.SEQUENTIAL[4], zorder=3)
    ax.axvline(vals.mean(), color=viz.INK, linewidth=1.5, linestyle="--",
               zorder=4)
    ax.annotate(f"mean {vals.mean():.3f}", (vals.mean(), ax.get_ylim()[1] * 0.92),
                xytext=(-6, 0), textcoords="offset points", ha="right",
                fontsize=8, color=viz.INK)
    ax.set_xlabel("F1 between the two reference annotations")
    ax.set_ylabel("RNAs")
    viz.panel_letter(ax, "C")
    ax.set_title(f"Same sequence, different answer (n={len(vals)})",
                 loc="left", fontsize=10)

    fig.tight_layout()
    out = ROOT / "results" / "figures" / "figure12_bands.pdf"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")

    src = wide.reindex(present).reset_index()
    src.insert(1, "n", [counts[b] for b in present])
    src.to_csv(ROOT / "results" / "plot_data" / "figure12_bands.tsv",
               sep="\t", index=False)
    print(f"wrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
