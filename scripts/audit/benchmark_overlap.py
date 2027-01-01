#!/usr/bin/env python
"""How much sequence every audited test set shares with every other.

Round 4 asks for the non-independence between benchmarks to be handled rather
than assumed away.  Two evaluations that share most of their RNAs are not two
pieces of evidence, and a reader totting up "wins across benchmarks" needs to
know which of them are the same molecules under different names.

Overlap is measured on exact sequence, not on identifiers: the collections use
incompatible naming, and the same molecule appears as ``5s_Escherichia-coli-4``
in one and ``bpRNA_CRW_...`` in another.  The matrix is asymmetric by design --
reported as "share of row's RNAs that occur in column" -- because the sets
differ in size and a symmetric Jaccard would hide that a small set is wholly
contained in a large one.

Outputs ``results/tables/benchmark_overlap.tsv`` (long form, both directions)
and a heatmap.

Usage::

    python scripts/audit/benchmark_overlap.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "audit"))

from bpfold_tier_c import REF_DIR, TESTSETS, collect  # noqa: E402
from rba5 import rnallm, viz  # noqa: E402

OUT = ROOT / "results" / "tables"


def testset_sequences() -> dict[str, set[str]]:
    """The distinct test sets, each as a set of sequences."""
    sets: dict[str, set[str]] = {}

    ref_a = rnallm.load_sequences("ArchiveII")
    sets["ArchiveII (3,864)"] = set(ref_a.sequence)

    ref_p = rnallm.load_sequences("PDB-RNA")
    test, _ = rnallm.split_ids("PDB-RNA")
    sets["PDB-RNA (62)"] = set(ref_p.loc[test].sequence)

    ref_b = rnallm.load_sequences("bpRNA")
    for name, part in (("bpRNA TS0 (1,305)", "TS0"), ("bpRNA-new (5,401)", "new")):
        ids, _ = rnallm.split_ids("bpRNA_TS0" if part == "TS0" else "bpRNA_new")
        sets[name] = set(ref_b.loc[ids].sequence)

    ref_r = rnallm.load_sequences("RNAstralign", "sincFold")
    sets["RNAstralign (22,611)"] = set(ref_r.sequence)

    for name, label in (("archiveII", "archiveII (3,966)"),
                        ("Rfam12.3-14.10", "Rfam 12.3-14.10 (10,791)"),
                        ("PDB_test", "PDB test (116)")):
        d = REF_DIR / TESTSETS[name]["ref"]
        if d.exists():
            sets[label] = {seq for seq, _bp in collect(d).values()}

    # The training sets the audited models actually used, so the matrix shows
    # test-against-train as well as test-against-test.
    tr_ids, _ = rnallm.split_ids("bpRNA_TS0")
    _t, train_ids = rnallm.split_ids("bpRNA_TS0")
    sets["[train] bpRNA TR0+VL0 (12,114)"] = set(ref_b.loc[train_ids].sequence)
    return sets


def main() -> int:
    sets = testset_sequences()
    names = list(sets)
    print("sets:")
    for n in names:
        print(f"  {n:<34} {len(sets[n]):6d} distinct sequences")

    rows = []
    M = np.zeros((len(names), len(names)))
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            inter = len(sets[a] & sets[b])
            share = inter / len(sets[a]) if sets[a] else 0.0
            M[i, j] = share
            if i != j:
                rows.append({
                    "row_set": a, "col_set": b,
                    "n_row": len(sets[a]), "n_col": len(sets[b]),
                    "n_shared_sequences": inter,
                    "share_of_row_in_col": round(share, 6),
                })
    df = pd.DataFrame(rows).sort_values("share_of_row_in_col", ascending=False)
    df.to_csv(OUT / "benchmark_overlap.tsv", sep="\t", index=False)

    print("\nlargest overlaps (share of row found in column):")
    print(df.head(12).to_string(index=False))

    viz.use_style()
    fig, ax = plt.subplots(figsize=(7.0, 5.4))
    # One hue, light to dark: this is a magnitude, so a sequential ramp, never
    # a rainbow.
    cmap = plt.matplotlib.colors.LinearSegmentedColormap.from_list(
        "seq", viz.SEQUENTIAL)
    im = ax.imshow(M, cmap=cmap, vmin=0, vmax=1)
    # The house style turns a grid on by default, which on an image draws
    # white rules straight through the cells.
    ax.grid(False)
    ax.set_xticks(range(len(names)), names, rotation=40, ha="right", fontsize=6.5)
    ax.set_yticks(range(len(names)), names, fontsize=6.5)
    for i in range(len(names)):
        for j in range(len(names)):
            if M[i, j] >= 0.005:
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                        fontsize=5.8,
                        color="white" if M[i, j] > 0.55 else viz.INK)
    ax.set_title("Share of the row's sequences that also occur in the column",
                 fontsize=7.5, loc="left")
    fig.colorbar(im, ax=ax, shrink=0.7, label="share of row")
    fig.tight_layout()
    out = ROOT / "results" / "figures" / "figure10_benchmark_overlap.pdf"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=200)
    print(f"\nwrote {OUT / 'benchmark_overlap.tsv'} and {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
