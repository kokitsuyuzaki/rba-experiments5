#!/usr/bin/env python3
"""Figure: where retrieval wins and where it does not, against similarity.

For every audited setting, each test RNA is binned by its maximum sequence
identity to that setting's own training set --- computed by exhaustive
Needleman--Wunsch, so the bin edge is exact --- and the mean F of the
retrieval baseline is plotted against the mean F of the best published
method on the same RNAs.

The figure exists to make one comparison impossible to miss: the baseline's
curve rises steeply with similarity while the published methods' curves are
much flatter, and the two cross. Reading a single headline F tells you where
a method sits on its own curve only if you also know the benchmark's identity
profile, which papers do not report.

Each panel carries the bin counts, because the high-identity bins carry most
of the RNAs in some settings and almost none in others, and a curve drawn
without them invites the reader to weight the bins equally when the benchmark
does not.

Usage:
    python scripts/figures/figure11_identity_curves.py
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import matplotlib.pyplot as plt
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from rba5 import viz  # noqa: E402

PRED = ROOT / "results" / "predictions" / "rnallm"
TAB = ROOT / "results" / "tables"

#: Settings to draw, with the published method to compare against.  The
#: comparator is the setting's own leader, named here so the figure cannot
#: silently switch to whichever method happens to suit the story.
PANELS = [
    ("ArchiveII_kfold", "ArchiveII, random 5-fold", "ERNIE-RNA"),
    ("bpRNA_TS0", "bpRNA TS0", "ERNIE-RNA"),
    ("bpRNA_new", "bpRNA-new", "ERNIE-RNA"),
    ("PDB-RNA", "PDB-RNA", "RiNALMo"),
]

BINS = [(0.0, 0.5, "<50"), (0.5, 0.6, "50-60"), (0.6, 0.7, "60-70"),
        (0.7, 0.8, "70-80"), (0.8, 0.9, "80-90"), (0.9, 1.01, ">=90")]


def load(setting: str) -> pd.DataFrame | None:
    pub_path = TAB / "rnallm" / f"per_sequence_{setting}.tsv"
    if not pub_path.exists():
        return None
    pub = pd.read_csv(pub_path, sep="\t")[["id", "llm", "f1"]]
    pub.columns = ["rna_id", "method", "f1"]
    frames = []
    for f in sorted(PRED.glob(f"{setting}*.tsv.gz")):
        d = pd.read_csv(f, sep="\t")
        frames.append(d)
    if not frames:
        return None
    base = pd.concat(frames, ignore_index=True)
    ident = base[base.method == "B1f"][["rna_id", "nn_identity"]]
    scores = pd.concat(
        [pub, base[base.abstained == 0][["rna_id", "method", "f1"]]],
        ignore_index=True)
    return scores.merge(ident, on="rna_id", how="left")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/figures/figure11_identity_curves.pdf")
    ap.add_argument("--out-data", default="results/plot_data/figure11_identity_curves.tsv")
    args = ap.parse_args()
    viz.use_style()

    panels = [(s, t, c) for s, t, c in PANELS if load(s) is not None]
    fig, axes = plt.subplots(1, len(panels), figsize=(2.0 * len(panels) + 0.8, 2.9),
                             sharey=True)
    if len(panels) == 1:
        axes = [axes]

    rows = []
    for ax, (setting, title, comparator) in zip(axes, panels):
        d = load(setting)
        xs, yb, ym, ns = [], [], [], []
        for lo, hi, label in BINS:
            sel = d[(d.nn_identity >= lo) & (d.nn_identity < hi)]
            ids = set(sel.rna_id)
            if len(ids) < 5:
                continue
            b = d[(d.method == "B1f") & d.rna_id.isin(ids)].f1
            m = d[(d.method == comparator) & d.rna_id.isin(ids)].f1
            if b.empty or m.empty:
                continue
            xs.append(label)
            yb.append(b.mean())
            ym.append(m.mean())
            ns.append(len(ids))
            rows.append({"setting": setting, "bin": label, "n": len(ids),
                         "b1f": round(b.mean(), 6),
                         "comparator": comparator, "comparator_f1": round(m.mean(), 6)})
        ax.plot(xs, yb, "-o", color=viz.ROLE["transfer"], ms=4.2, lw=1.6,
                zorder=4, label="1-NN transfer")
        ax.plot(xs, ym, "-s", color=viz.ROLE["model"], ms=4.0, lw=1.6,
                zorder=4, label=comparator)
        # The count goes inside the tick label rather than beside it: as a
        # separate annotation under the axis it printed on top of the
        # rotated labels.
        ax.set_xticks(range(len(xs)), [f"{x}\n$n$={n}" for x, n in zip(xs, ns)])
        ax.set_title(title, fontsize=7, loc="left")
        ax.set_ylim(0, 1.0)
        ax.grid(axis="y", color=viz.GRID, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", labelsize=5.8)
        ax.legend(frameon=False, fontsize=6, loc="upper left")
    axes[0].set_ylabel("mean $F_1$")
    fig.supxlabel("maximum identity to the setting's own training set (%)",
                  fontsize=7, y=-0.04)
    fig.tight_layout()

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")
    od = ROOT / args.out_data
    od.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(od, sep="\t", index=False)
    print(f"wrote {out} and {od}")
    print(pd.DataFrame(rows).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
