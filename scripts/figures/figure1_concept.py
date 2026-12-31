#!/usr/bin/env python3
"""Figure 1: what 1-NN structure transfer does, on a real pair of RNAs.

The panel is drawn from an actual test RNA and the actual training RNA the
retrieval picked for it, with the real alignment and the real reference
structures, so the illustration is an instance of the procedure rather than a
drawing of it.  The example is chosen by rule -- the TS0 sequence whose best
identity is closest to the median, among those short enough to read -- and
the rule is in the code rather than in the choosing.

Source data: results/plot_data/figure1_example.tsv
"""
from __future__ import annotations

import argparse
import gzip
import csv
import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from rba5 import datasets as ds  # noqa: E402
from rba5.scoring import count_pairs  # noqa: E402
from rba5.similarity import align_global  # noqa: E402
from rba5.transfer import transfer_pairs  # noqa: E402
from rba5.viz import AXIS, GRID, INK, INK_SECONDARY, ROLE, panel_letter, use_style  # noqa: E402


def arc(ax, i, j, y0, color, max_height, span_scale, lw=1.0, alpha=0.9):
    """One base pair as an arc whose height grows with the span it covers."""
    cx, r = (i + j) / 2, (j - i) / 2
    h = max_height * min(1.0, (r / span_scale) ** 0.5)
    t = np.linspace(0, np.pi, 60)
    ax.plot(cx + r * np.cos(t), y0 + h * np.sin(t),
            color=color, linewidth=lw, alpha=alpha, solid_capstyle="round")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="TS0")
    ap.add_argument("--train", default="TR0")
    ap.add_argument("--neighbours", default="results/tables/neighbours/TS0_vs_TR0.tsv.gz")
    ap.add_argument("--max-length", type=int, default=90)
    ap.add_argument("--out", default="results/figures/figure1_concept.pdf")
    args = ap.parse_args()

    use_style()
    test, train = ds.load(args.test), ds.load(args.train)

    best: dict[str, tuple[str, float]] = {}
    opener = gzip.open if args.neighbours.endswith(".gz") else open
    with opener(args.neighbours, "rt") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if int(row["rank"]) == 1:
                best[row["query_id"]] = (row["template_id"], float(row["identity"]))

    eligible = [(k, v) for k, v in best.items()
                if k in test and test[k].length <= args.max_length and test[k].pairs]
    if not eligible:
        raise SystemExit("no test RNA short enough to draw")
    median_id = float(np.median([v[1] for v in best.values()]))
    rna_id, (tmpl_id, ident) = min(eligible, key=lambda kv: (abs(kv[1][1] - median_id), kv[0]))

    q, t = test[rna_id], train[tmpl_id]
    aln = align_global(q.seq, t.seq)
    moved, why = transfer_pairs(q.seq, t, alignment=aln, complementarity_filter=True)
    sc = count_pairs(moved, q.pairs, rule="exact")

    fig, ax = plt.subplots(figsize=(8.6, 3.4))
    n = q.length
    span_scale = max(1.0, max((j - i) / 2 for i, j in (t.pairs | q.pairs)))
    rows = [
        (2.70, t.pairs, ROLE["transfer"], f"training RNA {tmpl_id}, its known pairs",
         t.length),
        (1.50, moved, ROLE["model"], f"carried across the alignment: {len(moved)} pairs", n),
        (0.30, q.pairs, INK_SECONDARY, f"test RNA {rna_id}, reference pairs", n),
    ]
    for y0, pairs, color, label, length in rows:
        ax.hlines(y0, 1, length, color=AXIS, linewidth=1.1, zorder=2)
        for i, j in sorted(pairs):
            arc(ax, i, j, y0, color, 0.95, span_scale, lw=0.9)
        ax.text(-2, y0, label, fontsize=7.5, color=INK, ha="right", va="center")

    # the alignment, as the ladder of correspondences the pairs travel along
    t2q = aln.template_to_query()
    for ti, qi in sorted(t2q.items())[:: max(1, len(t2q) // 45)]:
        ax.plot([ti, qi], [2.70, 1.50], color=GRID, linewidth=0.5, zorder=1)

    ax.set_xlim(-max(n, t.length) * 0.52, max(n, t.length) + 2)
    ax.set_ylim(0.05, 3.95)
    ax.axis("off")
    ax.text(-max(n, t.length) * 0.52, 3.80,
            f"identity {ident:.0%}   ·   {why.get('dropped_unaligned', 0)} pairs dropped "
            f"for an unaligned end, {why.get('dropped_noncanonical', 0)} by the "
            f"complementarity filter   ·   F = {sc.f1:.2f}",
            fontsize=7, color=INK_SECONDARY, ha="left", va="bottom")
    panel_letter(ax, "", dx=0, dy=1)

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight", dpi=200)

    pd_path = pathlib.Path("results/plot_data/figure1_example.tsv")
    pd_path.parent.mkdir(parents=True, exist_ok=True)
    with pd_path.open("w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["field", "value"])
        for k, v in [("test_set", args.test), ("train_set", args.train),
                     ("test_rna", rna_id), ("template_rna", tmpl_id),
                     ("identity", f"{ident:.4f}"), ("median_identity_of_test_set",
                                                    f"{median_id:.4f}"),
                     ("test_length", n), ("template_length", t.length),
                     ("reference_pairs", len(q.pairs)), ("template_pairs", len(t.pairs)),
                     ("transferred_pairs", len(moved)),
                     ("dropped_unaligned", why.get("dropped_unaligned", 0)),
                     ("dropped_noncanonical", why.get("dropped_noncanonical", 0)),
                     ("f1_exact", f"{sc.f1:.4f}")]:
            w.writerow([k, v])
    print(f"wrote {out} and {pd_path}")
    print(f"  example: {rna_id} <- {tmpl_id}, identity {ident:.3f}, F {sc.f1:.3f}")


if __name__ == "__main__":
    main()
