#!/usr/bin/env python3
"""Figure 2: what each benchmark's test set already contains of its training set.

(a) The share of each test set that occurs verbatim in training, and the share
    that occurs there with an identical reference structure.  Only the second
    is direct label exposure; the first is a property of the benchmark.
(b) The distribution of maximum sequence identity to training, per benchmark,
    which is the continuous version of the same fact.
(c) What a copy scores against that exposure: one point per benchmark, the
    baseline's F against the share of its test set already in training.

Source data: results/tables/benchmark_exposure.tsv and the prediction tables.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from rba5.viz import INK, INK_SECONDARY, ROLE, SEQUENTIAL, SERIES, panel_letter, use_style  # noqa: E402

# label -> (neighbour table, prediction table, subset file or None)
SOURCES = {
    "ArchiveII as released by UFold (393)": (
        "results/tables/neighbours/archiveII_vs_RNAStrAlign600-train.tsv.gz",
        "results/predictions/archiveII_from_RNAStrAlign.tsv.gz",
        "/data/rba5/raw/ufold_gdrive/archiveII_ufold_ids.txt"),
    "ArchiveII, full (3966)": (
        "results/tables/neighbours/archiveII_vs_RNAStrAlign600-train.tsv.gz",
        "results/predictions/archiveII_from_RNAStrAlign.tsv.gz", None),
    "TS0 from TR0": ("results/tables/neighbours/TS0_vs_TR0.tsv.gz",
                     "results/predictions/TS0_from_TR0.tsv.gz", None),
    "TestSetA from TrainSetA": (
        "results/tables/neighbours/TestSetA_vs_TrainSetA.tsv.gz",
        "results/predictions/TestSetA_from_TrainSetA.tsv.gz", None),
    "TestSetB from TrainSetA": (
        "results/tables/neighbours/TestSetB_vs_TrainSetA.tsv.gz",
        "results/predictions/TestSetB_from_TrainSetA.tsv.gz", None),
    "bpRNA-new from TR0": ("results/tables/neighbours/bpRNAnew_vs_TR0.tsv.gz",
                           "results/predictions/bpRNAnew_from_TR0.tsv.gz", None),
}
SHORT = {
    "ArchiveII as released by UFold (393)": "ArchiveII\n(UFold's 393)",
    "ArchiveII, full (3966)": "ArchiveII\n(full)",
    "TS0 from TR0": "TS0",
    "TestSetA from TrainSetA": "TestSetA",
    "TestSetB from TrainSetA": "TestSetB",
    "bpRNA-new from TR0": "bpRNA-new",
}


def identities(path: str, subset: set[str] | None) -> np.ndarray:
    out = []
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if int(row["rank"]) != 1:
                continue
            if subset and row["query_id"] not in subset:
                continue
            out.append(float(row["identity"]))
    return np.array(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exposure", default="results/tables/benchmark_exposure.tsv")
    ap.add_argument("--baseline", default="B1f_transfer_filtered")
    ap.add_argument("--out", default="results/figures/figure2_exposure.pdf")
    args = ap.parse_args()

    use_style()
    ex = pd.read_csv(args.exposure, sep="\t").set_index("label")
    labels = [l for l in SOURCES if l in ex.index]

    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.3))

    # ---- (a) verbatim, and verbatim with the same structure ----------------
    ax = axes[0]
    y = np.arange(len(labels))
    verbatim = np.array([ex.loc[l, "L1_verbatim_in_training"] / ex.loc[l, "n_test"]
                         for l in labels])
    labelled = np.array([ex.loc[l, "L1s_same_sequence_and_structure"] / ex.loc[l, "n_test"]
                         for l in labels])
    ax.barh(y, verbatim, height=0.46, color=SEQUENTIAL[2], linewidth=0,
            label="sequence also in training")
    ax.barh(y, labelled, height=0.26, color=SEQUENTIAL[6], linewidth=0,
            label="and its reference structure")
    for yi, (l, v) in enumerate(zip(labels, verbatim)):
        count = int(ex.loc[l, "L1_verbatim_in_training"])
        if v > 0.05:
            ax.text(v + 0.012, yi, f"{v:.0%}", va="center", fontsize=7, color=INK)
        elif count:
            ax.text(0.012, yi, f"{count} sequences", va="center", fontsize=7,
                    color=INK_SECONDARY)
        else:
            ax.text(0.012, yi, "none", va="center", fontsize=7, color=INK_SECONDARY)
    ax.set_yticks(y)
    ax.set_yticklabels([SHORT[l] for l in labels], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.68)
    ax.set_xlabel("share of the test set")
    ax.set_title("What is already in the training set", loc="left")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", handlelength=1.1)
    panel_letter(ax, "a", dx=-0.30)

    # ---- (b) the identity distributions ------------------------------------
    ax = axes[1]
    data, keep = [], []
    for l in labels:
        nb, _pred, sub = SOURCES[l]
        if not pathlib.Path(nb).exists():
            continue
        s = {x.strip() for x in open(sub)} if sub else None
        v = identities(nb, s)
        if v.size:
            data.append(v)
            keep.append(l)
    parts = ax.violinplot(data, positions=np.arange(len(data)), widths=0.8,
                          showextrema=False, showmedians=True)
    for body in parts["bodies"]:
        body.set_facecolor(ROLE["transfer"])
        body.set_alpha(0.55)
        body.set_linewidth(0)
    parts["cmedians"].set_color(INK)
    parts["cmedians"].set_linewidth(1.1)
    ax.set_xticks(np.arange(len(keep)))
    ax.set_xticklabels([SHORT[l].replace("\n", " ") for l in keep], rotation=38,
                       ha="right", fontsize=6.8)
    ax.set_ylabel("maximum identity to the training set")
    ax.set_ylim(0.3, 1.02)
    ax.set_title("The same fact, continuously", loc="left")
    panel_letter(ax, "b", dx=-0.22)

    # ---- (c) exposure against what a copy scores ---------------------------
    ax = axes[2]
    xs, ys, names = [], [], []
    for l in labels:
        _nb, pred, sub = SOURCES[l]
        if not pathlib.Path(pred).exists():
            continue
        d = pd.read_csv(pred, sep="\t")
        if sub:
            ids = {x.strip() for x in open(sub)}
            d = d[d.rna_id.isin(ids)]
        d = d[d.method == args.baseline]
        if d.empty:
            continue
        xs.append(ex.loc[l, "L2_identity_median"])
        ys.append(d.f_mx.mean())
        names.append(SHORT[l].replace("\n", " "))
    ax.scatter(xs, ys, s=44, color=ROLE["transfer"], edgecolor="#ffffff",
               linewidth=0.9, zorder=3)
    # the two ArchiveII points nearly coincide, so their labels are stacked
    offsets = {"ArchiveII (UFold's 393)": (0, 9), "ArchiveII (full)": (0, -13)}
    for x, y_, n in zip(xs, ys, names):
        dx, dy = offsets.get(n, (0, -12))
        ax.annotate(n, (x, y_), textcoords="offset points", xytext=(dx, dy),
                    fontsize=6.6, color=INK, ha="right" if dx == 0 and n.startswith("Archive")
                    else "center")
    ax.set_xlabel("median identity to the training set")
    ax.set_ylabel("F of 1-NN structure transfer")
    ax.set_xlim(0.45, 1.06)
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("What a copy is worth, by exposure", loc="left")
    panel_letter(ax, "c", dx=-0.22)

    fig.tight_layout(w_pad=2.4)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight", dpi=200)
    pd.DataFrame({"benchmark": names, "median_identity": xs,
                  "transfer_f": ys}).to_csv("results/plot_data/figure2_exposure.tsv",
                                            sep="\t", index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
