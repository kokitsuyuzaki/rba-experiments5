#!/usr/bin/env python3
"""Figure: how the reference structures were made, and what follows from it.

bpRNA's Rfam-derived reference structures were produced by projecting each
family's consensus structure onto its member sequences through an alignment --
the same operation structure transfer performs.  Panel (a) tests that directly:
for each source database, the share of reference base pairs a projection of the
Rfam 12.2 consensus structure reproduces.  Conserved structure alone would lift
every database; what separates generation from conservation is how many RNAs
reach near-total agreement, so panel (b) shows the share of RNAs at 99% or
more.

Panel (c) carries the consequence into performance: within the families bpRNA
populated from more than one database, with candidate count and length held
fixed, a template from the test RNA's own annotation route against one from the
Rfam consensus route.

Writes results/plot_data/figure6_annotation_provenance.tsv.
"""
from __future__ import annotations

import argparse
import collections
import csv
import pathlib
import statistics
import sys

import matplotlib.pyplot as plt

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from rba5.viz import INK, INK_SECONDARY, SERIES, panel_letter, use_style  # noqa: E402

ORDER = ["RFAM", "CRW", "SPR", "tmRNA", "RNP", "SRP"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provenance", default="results/tables/consensus_provenance_TS0.tsv")
    ap.add_argument("--within-family", default="results/plot_data/within_family_provenance_TS0.tsv")
    ap.add_argument("--out", default="results/figures/figure6_annotation_provenance.pdf")
    ap.add_argument("--plot-data", default="results/plot_data/figure6_annotation_provenance.tsv")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.provenance), delimiter="\t"))
    by_db = collections.defaultdict(list)
    for r in rows:
        parts = r["rna_id"].split("_")
        if len(parts) > 2:
            by_db[parts[1]].append(r)

    data = []
    for db in ORDER:
        rs = [r for r in by_db.get(db, []) if r["status"] == "ok"]
        if not rs:
            continue
        tot_ref = sum(int(r["n_ref"]) for r in rs)
        tot_agree = sum(int(r["n_agree"]) for r in rs)
        per = [float(r["explained"]) for r in rs if r["explained"]]
        data.append({
            "source_db": db, "n_rnas": len(rs), "n_ref_pairs": tot_ref,
            "n_reproduced": tot_agree,
            "share_of_pairs_reproduced": round(tot_agree / tot_ref, 6),
            "median_per_rna": round(statistics.median(per), 6),
            "n_at_99pct": sum(1 for v in per if v >= 0.99),
            "share_at_99pct": round(sum(1 for v in per if v >= 0.99) / len(per), 6),
        })

    out = pathlib.Path(args.plot_data)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(data[0]), delimiter="\t")
        w.writeheader()
        w.writerows(data)

    wf = []
    wfp = pathlib.Path(args.within_family)
    if wfp.exists():
        wf = list(csv.DictReader(open(wfp), delimiter="\t"))

    use_style()
    ncols = 3 if wf else 2
    fig, axes = plt.subplots(1, ncols, figsize=(3.6 * ncols, 3.5))
    ax1, ax2 = axes[0], axes[1]
    x = range(len(data))
    labels = [d["source_db"] for d in data]
    colors = [SERIES["orange"] if d["source_db"] == "RFAM" else SERIES["blue"]
              for d in data]

    ax1.bar(x, [d["share_of_pairs_reproduced"] for d in data], 0.68, color=colors)
    for i, d in enumerate(data):
        ax1.annotate(f"n={d['n_rnas']}", (i, d["share_of_pairs_reproduced"]),
                     xytext=(0, 3), textcoords="offset points", ha="center",
                     fontsize=7, color=INK_SECONDARY)
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(labels, rotation=20, ha="right")
    ax1.set_ylabel("reference pairs reproduced\nby the consensus projection")
    ax1.set_ylim(0, 1.05)
    panel_letter(ax1, "a")

    ax2.bar(x, [d["share_at_99pct"] for d in data], 0.68, color=colors)
    ax2.set_xticks(list(x))
    ax2.set_xticklabels(labels, rotation=20, ha="right")
    ax2.set_ylabel("RNAs whose reference is ≥ 99%\nexplained by the projection")
    ax2.set_ylim(0, 1.05)
    panel_letter(ax2, "b")

    if wf:
        ax3 = axes[2]
        own = [float(r["f1"]) for r in wf
               if r.get("same_route") == "True" and r.get("f1")]
        rfam = [float(r["f1"]) for r in wf
                if r.get("same_route") == "False" and r.get("template_db") == "RFAM"
                and r.get("f1")]
        parts = ax3.boxplot([own, rfam], widths=0.55, patch_artist=True,
                            showfliers=False, medianprops={"color": INK})
        for patch, c in zip(parts["boxes"], (SERIES["blue"], SERIES["orange"])):
            patch.set_facecolor(c)
            patch.set_edgecolor(INK)
            patch.set_linewidth(0.8)
        ax3.set_xticklabels([f"own route\n(n={len(own)})",
                             f"Rfam consensus\n(n={len(rfam)})"])
        ax3.set_ylabel("transfer F1 within one family,\ncandidate count held fixed")
        panel_letter(ax3, "c")

    fig.tight_layout()
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    fig.savefig(str(args.out).replace(".pdf", ".png"), dpi=200)
    for d in data:
        print(f"  {d['source_db']:<7} n={d['n_rnas']:<5} "
              f"pairs reproduced {d['share_of_pairs_reproduced']:.4f}  "
              f"at >=99%: {d['n_at_99pct']}/{d['n_rnas']}")
    print(f"\nwrote {args.out} and {out}")


if __name__ == "__main__":
    main()
