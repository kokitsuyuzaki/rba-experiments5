#!/usr/bin/env python3
"""Figure 4: prediction accuracy against train-test sequence similarity.

(a) F by identity stratum for the audited model, 1-NN structure transfer,
    RNAfold and retrieval-or-fold, with cluster-bootstrap intervals.
(b) The model's advantage over 1-NN structure transfer, by stratum, with the
    line at zero: the quantity the whole audit turns on.
(c) Where the strata are: the distribution of maximum identity, with the
    shuffled-training-set null marked, so that a stratum can be read against
    what identity means on this scale.

Source data: results/plot_data/similarity_TS0.tsv and
results/tables/similarity_strata_TS0.tsv.
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from rba5.viz import INK, INK_SECONDARY, ROLE, n_annotation, panel_letter, use_style  # noqa: E402

ORDER = ["<50", "50-60", "60-70", "70-80", "80-90", "90-100", "100"]
LABEL = {"<50": "<50", "50-60": "50–60", "60-70": "60–70", "70-80": "70–80",
         "80-90": "80–90", "90-100": "90–100", "100": "100"}
SERIES = [
    ("f_MXfold2", "MXfold2", ROLE["model"], "o"),
    ("f_B1f_transfer_filtered", "1-NN structure transfer", ROLE["transfer"], "s"),
    ("f_B3_retrieval_or_fold", "retrieval or RNAfold", ROLE["retrieval_fold"], "D"),
    ("f_B0_RNAfold", "RNAfold", ROLE["fold"], "^"),
]


def parse_ci(text: str) -> tuple[float, float]:
    if not isinstance(text, str) or not text.startswith("["):
        return (np.nan, np.nan)
    lo, hi = text.strip("[]").split(",")
    return float(lo), float(hi)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strata", default="results/tables/similarity_strata_TS0.tsv")
    ap.add_argument("--per-seq", default="results/plot_data/similarity_TS0.tsv")
    ap.add_argument("--null", default="results/tables/null_identity_TS0_TR0.tsv")
    ap.add_argument("--out", default="results/figures/figure4_similarity.pdf")
    args = ap.parse_args()

    use_style()
    st = pd.read_csv(args.strata, sep="\t")
    st = st[st.stratum.isin(ORDER) & (st.n > 0)].copy()
    st["pos"] = st.stratum.map({s: i for i, s in enumerate(ORDER)})
    st = st.sort_values("pos")
    per = pd.read_csv(args.per_seq, sep="\t")

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.1))

    # ---- (a) F by stratum -------------------------------------------------
    ax = axes[0]
    for col, label, color, marker in SERIES:
        if col not in st:
            continue
        ci = st[f"{col}_ci"].map(parse_ci)
        lo = np.array([c[0] for c in ci])
        hi = np.array([c[1] for c in ci])
        y = st[col].to_numpy()
        ax.plot(st.pos, y, color=color, marker=marker, markersize=4.2,
                markeredgecolor="#ffffff", markeredgewidth=0.8, label=label, zorder=3)
        ax.fill_between(st.pos, lo, hi, color=color, alpha=0.14, linewidth=0, zorder=1)
    ax.set_xticks(range(len(ORDER)))
    ax.set_xticklabels([LABEL[s] for s in ORDER], rotation=45, ha="right")
    ax.set_xlabel("maximum sequence identity to the training set (%)")
    ax.set_ylabel("F (the paper's own scoring)")
    ax.set_ylim(0, 1.0)
    ax.set_title("Accuracy by similarity to TR0", loc="left")
    ax.legend(loc="upper left", handlelength=1.4)
    # strata that no test RNA falls into are kept on the axis and marked, so the
    # gap reads as "TS0 contains nothing this similar to TR0" rather than as a
    # missing measurement
    present = set(st.stratum)
    for i, s in enumerate(ORDER):
        if s not in present:
            ax.text(i, 0.02, "n = 0", rotation=90, ha="center", va="bottom",
                    fontsize=6.2, color=INK_SECONDARY)
    panel_letter(ax, "a")

    # ---- (b) advantage over structure transfer ----------------------------
    ax = axes[1]
    gain_col = "gain_MXfold2_over_B1f_transfer_filtered"
    ci = st[f"{gain_col}_ci"].map(parse_ci)
    lo = np.array([c[0] for c in ci])
    hi = np.array([c[1] for c in ci])
    y = st[gain_col].to_numpy()
    colors = [ROLE["model"] if v > 0 else ROLE["transfer"] for v in y]
    ax.axhline(0, color=INK, linewidth=0.8, zorder=2)
    ax.vlines(st.pos, lo, hi, color=INK_SECONDARY, linewidth=1.1, zorder=3)
    ax.scatter(st.pos, y, c=colors, s=34, zorder=4, edgecolor="#ffffff", linewidth=0.8)
    for x, v, nn in zip(st.pos, y, st.n):
        ax.annotate(f"n={nn}", (x, hi[list(st.pos).index(x)]), textcoords="offset points",
                    xytext=(0, 4), ha="center", fontsize=6.2, color=INK_SECONDARY)
    ax.set_xticks(range(len(ORDER)))
    ax.set_xticklabels([LABEL[s] for s in ORDER], rotation=45, ha="right")
    ax.set_xlabel("maximum sequence identity to the training set (%)")
    ax.set_ylabel("F(MXfold2) − F(1-NN transfer)")
    ax.set_title("Advantage over copying a structure", loc="left")
    ax.annotate("model ahead", xy=(0.03, 0.93), xycoords="axes fraction",
                fontsize=7, color=INK_SECONDARY)
    ax.annotate("transfer ahead", xy=(0.03, 0.05), xycoords="axes fraction",
                fontsize=7, color=INK_SECONDARY)
    panel_letter(ax, "b")

    # ---- (c) the identity distribution and its null ------------------------
    ax = axes[2]
    bins = np.arange(0.30, 1.0001, 0.02)
    ax.hist(per.max_identity, bins=bins, color=ROLE["transfer"], alpha=0.75, linewidth=0)
    null_path = pathlib.Path(args.null)
    if null_path.exists():
        nl = pd.read_csv(null_path, sep="\t")
        med = float(nl.identity_null.median())
        hi_null = float(nl.identity_null.quantile(0.95))
        ax.axvline(med, color=INK, linewidth=1.0)
        ax.axvspan(float(nl.identity_null.min()), hi_null, color=INK_SECONDARY, alpha=0.16, linewidth=0)
        top = ax.get_ylim()[1]
        ax.annotate("best match to a\ndinucleotide-shuffled\ntraining set",
                    xy=(med, top * 0.55), xytext=(0.295, top * 0.99),
                    fontsize=6.6, color=INK, ha="left", va="top",
                    arrowprops=dict(arrowstyle="-", color=INK, linewidth=0.7,
                                    shrinkA=2, shrinkB=2))
    ax.set_xlabel("maximum sequence identity to the training set")
    ax.set_ylabel("test RNAs")
    ax.set_title("What the identity scale means", loc="left")
    n_annotation(ax, f"n = {len(per)} test RNAs")
    panel_letter(ax, "c")

    fig.tight_layout(w_pad=2.4)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight", dpi=200)
    print(f"wrote {out} and {out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
