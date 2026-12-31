#!/usr/bin/env python3
"""Figure 6: which base pairs the model gets that copying a neighbour does not.

Every reference base pair falls into exactly one of four cells, according to
whether the model found it and whether 1-NN structure transfer found it.  That
partition, and the two rates read off it, say something a table of F values
cannot: whether a model that scores higher is finding *different* pairs or the
same ones.

(a) The partition of reference pairs, per test set.
(b) Recovery rate -- of the reference pairs transfer missed, the share the
    model found -- and retention rate -- of the pairs transfer found, the share
    the model kept.  Pooled over pairs, with cluster-bootstrap intervals.
(c) Recovery rate against similarity to the training set, which is where the
    two test sets separate.

Source data: results/plot_data/pair_decomposition_<test>_<model>.tsv.
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from rba5.stats import cluster_bootstrap_ratio  # noqa: E402
from rba5.viz import INK, INK_SECONDARY, ROLE, SERIES, panel_letter, use_style  # noqa: E402

CELLS = [
    ("both_right", "both found it", ROLE["model"]),
    ("model_only_right", "only the model", SERIES["aqua"]),
    ("transfer_only_right", "only transfer", ROLE["transfer"]),
    ("neither", "neither", "#d8d8d8"),
]
BINS = [0.0, 0.50, 0.60, 0.70, 0.80, 1.01]
BIN_LABEL = ["<50", "50–60", "60–70", "70–80", "≥80"]


def pooled_ci(num: np.ndarray, den: np.ndarray, clusters: np.ndarray) -> tuple[float, float, float]:
    """A rate pooled over pairs, resampled by cluster, NA when nothing is at risk."""
    return cluster_bootstrap_ratio(num, den, clusters, n_boot=4000, seed=11)


def load(path: str, clusters_path: str | None) -> pd.DataFrame:
    d = pd.read_csv(path, sep="\t")
    d["neither"] = d.n_ref - d.both_right - d.model_only_right - d.transfer_only_right
    if clusters_path and pathlib.Path(clusters_path).exists():
        cl = pd.read_csv(clusters_path, sep="\t")[["rna_id", "cluster_id"]]
        d = d.merge(cl, on="rna_id", how="left")
        d["cluster_id"] = d.cluster_id.fillna(d.rna_id)
    else:
        d["cluster_id"] = d.rna_id
    return d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", default=[
        "TS0=results/plot_data/pair_decomposition_TS0_MXfold2.tsv"
        ":results/tables/clusters_TS0_rfam.tsv",
        "bpRNA-new=results/plot_data/pair_decomposition_bpRNAnew_MXfold2.tsv"
        ":results/tables/clusters_bpRNAnew_rfam.tsv",
    ])
    ap.add_argument("--neighbours", nargs="*", default=[])
    ap.add_argument("--out", default="results/figures/figure6_pair_decomposition.pdf")
    args = ap.parse_args()

    use_style()
    data = {}
    for spec in args.inputs:
        name, rest = spec.split("=", 1)
        path, clusters = rest.split(":", 1)
        data[name] = load(path, clusters)

    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.2))

    # ---- (a) the partition of reference pairs ------------------------------
    ax = axes[0]
    names = list(data)
    y = np.arange(len(names))
    left = np.zeros(len(names))
    for key, label, color in CELLS:
        w = np.array([data[n][key].sum() / data[n].n_ref.sum() for n in names])
        ax.barh(y, w, left=left, height=0.46, color=color, linewidth=0)
        for yi, (wi, li) in enumerate(zip(w, left)):
            if wi > 0.055:
                ax.text(li + wi / 2, yi, f"{wi:.0%}", ha="center", va="center",
                        fontsize=7, color="#ffffff" if color != "#d8d8d8" else INK)
        left += w + 0.004  # 2px-equivalent surface gap between segments
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("share of the reference base pairs")
    ax.set_title("Who found which reference pair", loc="left")
    ax.grid(axis="y", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _k, _l, c in CELLS]
    ax.legend(handles, [l for _k, l, _c in CELLS], loc="lower left",
              bbox_to_anchor=(0.0, 1.14), ncol=2, handlelength=1.1, fontsize=7)
    for n, yi in zip(names, y):
        ax.text(0.0, yi + 0.30, f"{data[n].n_ref.sum():,} reference pairs",
                ha="left", va="bottom", fontsize=6.3, color=INK_SECONDARY)
    panel_letter(ax, "a", dy=1.30)

    # ---- (b) recovery and retention ---------------------------------------
    ax = axes[1]
    rates = [
        ("recovery", "recovery rate\nof pairs transfer missed,\nthe share the model found",
         "model_only_right", "ref_missed_by_transfer", SERIES["aqua"]),
        ("retention", "retention rate\nof pairs transfer found,\nthe share the model kept",
         "both_right", "ref_hit_by_transfer", ROLE["model"]),
    ]
    width = 0.34
    rows = []
    for j, (_key, _lab, num_c, den_c, color) in enumerate(rates):
        for i, n in enumerate(names):
            d = data[n]
            pt, lo, hi = pooled_ci(d[num_c].to_numpy(float), d[den_c].to_numpy(float),
                                   d.cluster_id.to_numpy())
            x = j + (i - 0.5) * width
            ax.bar(x, pt, width=width * 0.88, color=color,
                   alpha=1.0 if i == 0 else 0.55, linewidth=0)
            ax.vlines(x, lo, hi, color=INK, linewidth=1.0)
            ax.text(x, hi + 0.015, f"{pt:.2f}", ha="center", va="bottom",
                    fontsize=7, color=INK)
            ax.text(x, 0.02, n, ha="center", va="bottom", rotation=90,
                    fontsize=6.6, color="#ffffff")
            rows.append({"test_set": n, "rate": _key, "value": pt, "ci_low": lo,
                         "ci_high": hi, "numerator": int(d[num_c].sum()),
                         "denominator": int(d[den_c].sum())})
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["recovery rate", "retention rate"])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("share of base pairs")
    ax.set_title("What the model adds, and what it loses", loc="left")
    ax.grid(axis="x", visible=False)
    panel_letter(ax, "b", dy=1.30)

    # ---- (c) recovery against similarity ----------------------------------
    ax = axes[2]
    for i, n in enumerate(names):
        d = data[n].copy()
        d["bin"] = pd.cut(d.nn_identity, BINS, labels=BIN_LABEL, right=False)
        xs, ys, los, his, ns = [], [], [], [], []
        for k, lab in enumerate(BIN_LABEL):
            g = d[d.bin == lab]
            # a bin carried by a handful of sequences is left out rather than
            # drawn with an interval wide enough to mean nothing
            if len(g) < 20 or g.ref_missed_by_transfer.sum() == 0:
                continue
            pt, lo, hi = pooled_ci(g.model_only_right.to_numpy(float),
                                   g.ref_missed_by_transfer.to_numpy(float),
                                   g.cluster_id.to_numpy())
            xs.append(k); ys.append(pt); los.append(lo); his.append(hi); ns.append(len(g))
        color = ROLE["model"] if i == 0 else ROLE["transfer"]
        marker = "o" if i == 0 else "s"
        ax.plot(xs, ys, color=color, marker=marker, markersize=4.2,
                markeredgecolor="#ffffff", markeredgewidth=0.8, zorder=3)
        ax.fill_between(xs, los, his, color=color, alpha=0.14, linewidth=0, zorder=1)
        if xs:
            ax.annotate(n, xy=(xs[-1], ys[-1]), xytext=(4, 0), textcoords="offset points",
                        fontsize=7, color=INK, va="center")
    ax.set_xticks(range(len(BIN_LABEL)))
    ax.set_xticklabels(BIN_LABEL)
    ax.set_xlim(-0.3, len(BIN_LABEL) - 0.1)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("maximum sequence identity to the training set (%)")
    ax.set_ylabel("recovery rate")
    ax.set_title("Recovery where retrieval fails", loc="left")
    panel_letter(ax, "c", dy=1.30)

    fig.tight_layout(w_pad=2.6)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight", dpi=200)
    pd.DataFrame(rows).to_csv("results/plot_data/figure6_rates.tsv", sep="\t", index=False)
    print(f"wrote {out} and results/plot_data/figure6_rates.tsv")


if __name__ == "__main__":
    main()
