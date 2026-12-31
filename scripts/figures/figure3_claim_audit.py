#!/usr/bin/env python3
"""Figure 3: each comparison as the original paper printed it, and with the
baselines inserted.

(a) Dot plot per comparison: the published values the paper itself reported,
    then the baselines, on the paper's own metric and its own scoring code.
    One row per comparison; the proposed method is the anchor.
(b) Original margin against audited margin.  A point below the diagonal is a
    comparison whose lead shrank once a baseline was admitted; a point below
    zero on the vertical axis is a lead that was lost.

Source data: results/tables/audited_tables_<audit>.tsv and
results/tables/claim_audit_<audit>.tsv.
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from rba5.viz import AXIS, INK, INK_SECONDARY, ROLE, panel_letter, use_style  # noqa: E402

# the baselines we show, in a fixed order with fixed colors, so a method keeps
# one color across every figure in the paper
BASELINE_STYLE = {
    "B1f_transfer_filtered": ("1-NN structure transfer", ROLE["transfer"], "s"),
    "B3_retrieval_or_fold": ("retrieval or RNAfold", ROLE["retrieval_fold"], "D"),
    "B0_RNAfold": ("RNAfold", ROLE["fold"], "^"),
}
TITLE = {
    "A01-T2-seqwise": "MXfold2 Table 2, sequence-wise (TS0)",
    "A01-T2-famwise": "MXfold2 Table 2, family-wise (bpRNA-new)",
    "A01-F3-TestSetA": "MXfold2 Figure 3, TestSetA",
    "A01-F3-TestSetB": "MXfold2 Figure 3, TestSetB",
    "A02-ArchiveII": "UFold Figure 2, ArchiveII (393)",
    "A02-TS0": "UFold Figure 3, TS0",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audited", nargs="+",
                    default=["results/tables/audited_tables_A01_MXfold2.tsv",
                             "results/tables/audited_tables_A02_UFold.tsv"])
    ap.add_argument("--audit", nargs="+",
                    default=["results/tables/claim_audit_A01_MXfold2.tsv",
                             "results/tables/claim_audit_A02_UFold.tsv"])
    ap.add_argument("--out", default="results/figures/figure3_claim_audit.pdf")
    args = ap.parse_args()

    use_style()
    tab = pd.concat([pd.read_csv(f, sep="\t") for f in args.audited],
                    ignore_index=True)
    # the audited table names the row's part as `kind`; published rows carry the
    # paper's printed value, added rows carry only ours
    tab["role"] = tab["kind"].replace({"added_baseline": "baseline"})
    tab["value"] = tab["published"].where(tab["published"].notna(),
                                          tab["reconstructed"]).astype(float)
    aud = pd.concat([pd.read_csv(f, sep="\t") for f in args.audit],
                    ignore_index=True)

    comparisons = [c for c in TITLE if c in set(tab.comparison_id)]
    fig = plt.figure(figsize=(10.4, 1.05 + 1.35 * len(comparisons)))
    gs = fig.add_gridspec(len(comparisons), 2, width_ratios=[1.75, 1.0],
                          hspace=0.75, wspace=0.28)

    for i, comp in enumerate(comparisons):
        ax = fig.add_subplot(gs[i, 0])
        sub = tab[tab.comparison_id == comp].copy()
        pub = sub[sub.role.isin(["proposed", "competitor"])].sort_values("value")
        base = sub[(sub.role == "baseline") & sub.method.isin(BASELINE_STYLE)]

        y = np.arange(len(pub))
        ax.hlines(y, 0, pub.value, color="#e7e7e7", linewidth=0.8, zorder=1)
        colors = [ROLE["model"] if r == "proposed" else INK_SECONDARY for r in pub.role]
        ax.scatter(pub.value, y, c=colors, s=26, zorder=3,
                   edgecolor="#ffffff", linewidth=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels(pub.method, fontsize=7)
        for lbl, m in zip(ax.get_yticklabels(), pub.role):
            lbl.set_color(INK if m == "proposed" else INK_SECONDARY)

        # The baselines are rules across the panel rather than rows, because
        # they are not part of the paper's table; each carries its own marker
        # at the top so the legend is not the only thing telling them apart.
        for _, r in base.iterrows():
            if r.method not in BASELINE_STYLE:
                continue
            name, color, marker = BASELINE_STYLE[r.method]
            ax.axvline(r.value, color=color, linewidth=1.2, zorder=2, alpha=0.9)
            ax.plot([r.value], [len(pub) - 0.2], marker=marker, color=color,
                    markersize=4.6, markeredgecolor="#ffffff", markeredgewidth=0.8,
                    clip_on=False, zorder=5,
                    label=name if i == 0 else "_nolegend_")
        # the axis spans only what this panel shows; the negative controls are
        # in the table but would otherwise stretch every panel down to zero
        lo = min(pub.value.min(), base.value.min()) - 0.04
        hi = max(pub.value.max(), base.value.max()) + 0.04
        ax.set_xlim(lo, hi)
        ax.set_ylim(-0.7, len(pub) + 0.5)
        ax.set_title(TITLE[comp], loc="left", fontsize=8.5)
        ax.grid(axis="y", visible=False)
        if i == len(comparisons) - 1:
            ax.set_xlabel("F (the paper's own scoring)")
        if i == 0:
            panel_letter(ax, "a", dx=-0.30, dy=1.30)
            ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.14), ncol=3,
                      handlelength=1.2, columnspacing=1.4, fontsize=7)

    # ---- (b) original against audited margin ------------------------------
    ax = fig.add_subplot(gs[:, 1])
    pri = aud[(aud.is_primary_baseline == True) | (aud.baseline == "B1f_transfer_filtered")]  # noqa: E712
    pri = pri.drop_duplicates("comparison_id")
    lim = max(0.12, float(np.nanmax(np.abs(np.r_[pri.original_margin, pri.audited_margin]))) * 1.25)
    ax.axhspan(-lim, 0, color="#f47230", alpha=0.08, linewidth=0)
    ax.plot([-lim, lim], [-lim, lim], color=AXIS, linewidth=0.8, zorder=1)
    ax.axhline(0, color=INK, linewidth=0.8, zorder=2)
    for _, r in pri.iterrows():
        kept = r.audited_margin > 0
        ax.annotate("", xy=(r.original_margin, r.audited_margin),
                    xytext=(r.original_margin, r.original_margin),
                    arrowprops=dict(arrowstyle="-|>", color=INK_SECONDARY,
                                    linewidth=0.9, shrinkA=0, shrinkB=2))
        ax.scatter([r.original_margin], [r.audited_margin], s=38, zorder=4,
                   color=ROLE["model"] if kept else ROLE["transfer"],
                   edgecolor="#ffffff", linewidth=0.8)
        ax.annotate(TITLE.get(r.comparison_id, r.comparison_id).split(",")[-1].strip(),
                    xy=(r.original_margin, r.audited_margin), xytext=(5, -1),
                    textcoords="offset points", fontsize=6.4, color=INK, va="center")
    ax.set_xlim(-lim * 0.25, lim)
    ax.set_ylim(-lim, lim * 0.6)
    ax.set_xlabel("original margin: proposed − best competitor")
    ax.set_ylabel("audited margin:\nproposed − max(competitor, 1-NN transfer)")
    ax.set_title("What inserting the baseline does", loc="left", fontsize=8.5)
    ax.annotate("lead lost", xy=(0.03, 0.06), xycoords="axes fraction",
                fontsize=7, color=INK_SECONDARY)
    ax.annotate("lead kept", xy=(0.03, 0.93), xycoords="axes fraction",
                fontsize=7, color=INK_SECONDARY)
    panel_letter(ax, "b", dx=-0.22, dy=1.04)

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight", dpi=200)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
