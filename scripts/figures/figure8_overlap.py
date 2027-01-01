#!/usr/bin/env python3
"""Figure: what each benchmark shares with its own training set.

Left: for every audited evaluation setting, the share of test RNAs that have
a byte-identical sequence in that setting's training set, and the share that
share the reference structure too.  The two bars are nested, not stacked: OV2
is a subset of OV1, and the gap between them is the cases where one sequence
carries two different annotated structures.

Right: the dictionary baseline's reach.  For each setting, how much of the
test set a verbatim sequence lookup covers, and what it scores on the part it
covers.  Coverage and accuracy are plotted as two marks on one row because
reporting either alone is misleading: a dictionary that covers 18% at F1 0.99
and one that covers 100% at F1 0.18 are not the same finding.

Settings with no overlap at all are kept in the figure rather than dropped.
A zero is the result for a split built to have none, and leaving it out would
turn a figure about benchmark construction into a figure about the subset of
benchmarks that leak.

Usage:
    python scripts/figures/figure8_overlap.py \
        --overlap results/tables/exact_overlap_by_setting.tsv \
        --dictionary results/tables/exact_dictionary_baseline.tsv \
        --out results/figures/figure8_overlap.pdf
"""
from __future__ import annotations

import argparse
import csv
import pathlib
import sys

import matplotlib.pyplot as plt

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from rba5 import viz  # noqa: E402

#: Shorter names for the axis; the registry keeps the full ones.
LABEL = {
    "RNAstralign_kfold": "RNAstralign, 5-fold",
    "ArchiveII_kfold": "ArchiveII, random 5-fold",
    "ArchiveII_famfold": "ArchiveII, leave-one-family-out",
    "PDB-RNA": "PDB-RNA",
    "bpRNA_TS0": "bpRNA TS0",
    "bpRNA_new": "bpRNA-new",
    "bpfold_PDB_test": "PDB test (BPfold)",
    "bpfold_bpRNA": "bpRNA TS0 (BPfold)",
    "bpfold_archiveII": "archiveII 3,966 (BPfold)",
    "bpfold_bpRNAnew": "bpRNA-new (BPfold)",
    "bpfold_Rfam12.3-14.10": "Rfam 12.3-14.10 (BPfold)",
}


#: Overlap share is a magnitude, not a category, so panel (a)'s nested bars
#: are two steps of the house sequential ramp --- the same blue ramp figure
#: 10 uses for the same quantity.  They were the house orange against the
#: house red, which measures OKLab dE 9.4 at normal vision, below the 15
#: floor, and 3.2 to 4.2 under deuteranopia, protanopia and tritanopia, all
#: below the 6 floor; these two are 35.7 and 33.7 apart.
#:
#: Panel (b)'s coverage dot takes the outer bar's colour because it plots
#: the same number, and the diamond beside it takes the transfer orange
#: because what it measures is a retrieval score.
#: ``scripts/figures/check_figure_colours.py`` re-measures all of this.
OUTER = viz.SEQUENTIAL[2]
INNER = viz.SEQUENTIAL[6]

def read(path):
    with open(path) as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--overlap", default="results/tables/exact_overlap_by_setting.tsv")
    ap.add_argument("--dictionary", default="results/tables/exact_dictionary_baseline.tsv")
    ap.add_argument("--out", default="results/figures/figure8_overlap.pdf")
    ap.add_argument("--out-data", default="results/plot_data/figure8_overlap.tsv")
    args = ap.parse_args()

    viz.use_style()
    ov = read(args.overlap)
    dic = {r["setting"]: r for r in read(args.dictionary)}

    rows = []
    for r in ov:
        s = r["setting"]
        d = dic.get(s, {})
        rows.append({
            "setting": s,
            "label": LABEL.get(s, s),
            "n_test": int(r["n_test"]),
            "ov1_share": float(r["OV1_share"]),
            "ov2_share": float(r["OV2_share"]),
            "coverage": float(d["coverage"]) if d.get("coverage") else 0.0,
            "dict_f1": float(d["mean_f1_on_covered"]) if d.get("mean_f1_on_covered") else float("nan"),
        })
    rows.sort(key=lambda x: -x["ov1_share"])

    fig, (axl, axr) = plt.subplots(1, 2, figsize=(7.2, 2.9), width_ratios=[1.0, 1.0])
    ypos = range(len(rows))
    labels = [r["label"] for r in rows]

    # --- left: nested overlap shares -------------------------------------
    axl.barh([y + 0.0 for y in ypos], [r["ov1_share"] for r in rows],
             height=0.62, color=OUTER, zorder=3,
             label="identical sequence in training")
    axl.barh([y + 0.0 for y in ypos], [r["ov2_share"] for r in rows],
             height=0.34, color=INNER, zorder=4,
             label="identical sequence and structure")
    axl.set_yticks(list(ypos), labels)
    axl.invert_yaxis()
    axl.set_xlabel("share of test RNAs")
    axl.set_xlim(0, max(0.25, max(r["ov1_share"] for r in rows) * 1.18))
    axl.grid(axis="x", color=viz.GRID, zorder=0)
    axl.set_axisbelow(True)
    axl.legend(loc="lower right", frameon=False, fontsize=6.5)
    viz.panel_letter(axl, "a")
    axl.set_title("Overlap with the setting's own training set", fontsize=7.5, loc="left")

    # --- right: dictionary coverage and what it scores there --------------
    for y, r in zip(ypos, rows):
        axr.plot([0, r["coverage"]], [y, y], color=viz.GRID, lw=1.4, zorder=2,
                 solid_capstyle="butt")
        axr.plot([r["coverage"]], [y], "o", ms=5.0, color=OUTER,
                 zorder=4, label="coverage" if y == 0 else None)
        if r["coverage"] > 0 and r["dict_f1"] == r["dict_f1"]:
            axr.plot([r["dict_f1"]], [y], "D", ms=4.6, color=viz.ROLE["transfer"],
                     zorder=4, label="F1 where it answers" if y == 0 else None)
    axr.set_yticks(list(ypos), ["" for _ in labels])
    axr.invert_yaxis()
    axr.set_xlabel("share of test set / F1")
    axr.set_xlim(-0.02, 1.04)
    axr.grid(axis="x", color=viz.GRID, zorder=0)
    axr.set_axisbelow(True)
    handles, lab = axr.get_legend_handles_labels()
    if handles:
        axr.legend(handles, lab, loc="lower right", frameon=False, fontsize=6.5)
    viz.panel_letter(axr, "b")
    axr.set_title("Verbatim-lookup baseline", fontsize=7.5, loc="left")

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
