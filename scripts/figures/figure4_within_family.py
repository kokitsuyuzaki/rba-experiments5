#!/usr/bin/env python3
"""Figure: what the family gives, and what choosing within it adds.

Two questions, one panel each.

Left: how well does copying a same-family training RNA do, as the candidate is
chosen in different ways?  The ladder runs from the nearest member down through
a random one, the median one and the most distant one, to the structures left
when the family is removed entirely.  F4 is exact rather than sampled -- every
same-family candidate was transferred -- so the random case is a population
mean, not an estimate, and carries no sampling interval.  The two trained
comparators are drawn as reference lines because they answer a different
question and must not read as a sixth way of choosing a template.

Right: the part of that which is retrieval rather than family membership.  For
each test RNA the family offers some number of candidates, and the benefit of
picking the nearest over a random one is plotted against that number.  RNAs
whose family has exactly one training member are shown but not scored, since
with one candidate there is nothing to choose and the two conditions are the
same number by construction.

Usage:
    python scripts/figures/figure4_within_family.py \
        --family results/plot_data/family_vs_identity_TS0.tsv \
        --out results/figures/figure4_within_family.pdf \
        --out-data results/plot_data/figure4_within_family.tsv
"""
from __future__ import annotations

import argparse
import csv
import pathlib
import statistics
import sys

import matplotlib.pyplot as plt

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from rba5.stats import paired_difference  # noqa: E402
from rba5.viz import INK, INK_SECONDARY, ROLE, panel_letter, use_style  # noqa: E402

# How the template is chosen, worst-case last.  The label says what was done,
# not which column it came from, because the reader has not seen the columns.
LADDER = [
    ("f_F1_family_only", "the nearest member\nof the family", ROLE["transfer"]),
    ("f_F4_family_random_exact", "a member chosen\nat random", ROLE["control"]),
    ("f_F6_family_median", "the median-ranked\nmember", ROLE["control"]),
    ("f_F5_family_farthest", "the most distant\nmember", ROLE["control"]),
    ("f_F2_family_excluded", "nothing from the\nfamily at all", ROLE["control"]),
]
BANDS = [(1, 1, "1"), (2, 3, "2–3"), (4, 9, "4–9"), (10, 29, "10–29"),
         (30, 99, "30–99"), (100, 10 ** 9, "100+")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--out-data", required=True)
    args = ap.parse_args()

    rows = [r for r in csv.DictReader(open(args.family), delimiter="\t")
            if r["f_F1_family_only"]]
    clusters = {r["rna_id"]: r["rfam_acc"] for r in rows}
    print(f"{len(rows)} TS0 RNAs with a same-family training candidate")

    out_rows = []
    use_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.9),
                                   width_ratios=[1, 1.1])

    # ---- left: the ladder of ways to choose ---------------------------
    means, labels, colors = [], [], []
    for col, label, color in LADDER:
        v = [float(r[col]) for r in rows if r[col]]
        means.append(statistics.fmean(v))
        labels.append(label)
        colors.append(color)
        out_rows.append({"panel": "A", "condition": label.replace("\n", " "),
                         "n": len(v), "mean_f1": round(means[-1], 6),
                         "band": "", "benefit": "", "ci_low": "", "ci_high": ""})
    y = range(len(means))
    ax1.barh(list(y), means, height=0.56, color=colors, zorder=3)
    for i, (m, c) in enumerate(zip(means, colors)):
        ax1.text(m + 0.014, i, f"{m:.3f}", va="center", fontsize=8.5, color=INK,
                 zorder=5, bbox=dict(boxstyle="square,pad=0.08", fc="white",
                                     ec="none"))
    ax1.set_yticks(list(y))
    ax1.set_yticklabels(labels, fontsize=8.5)
    ax1.set_xlim(0, 1.02)
    ax1.set_ylim(len(means) - 0.5, -0.62)
    ax1.set_xlabel("mean F1 of the copied structure")

    # Trained comparators as reference lines: they answer a different question.
    # Labelled vertically inside the plot area: above the axes they collide
    # with each other and with the title.
    for name, value, dash in (("MXfold2", 0.582, (0, (4, 3))),
                              ("RNAfold", 0.508, (0, (1, 2)))):
        ax1.axvline(value, color=INK_SECONDARY, lw=1, ls=dash, zorder=1)
        ax1.text(value - 0.013, len(means) - 0.56, f"{name} {value:.3f}",
                 fontsize=7.5, color=INK_SECONDARY, ha="left", va="bottom",
                 rotation=90, zorder=5, clip_on=False,
                 bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
        out_rows.append({"panel": "A", "condition": f"{name} (reference line)",
                         "n": "", "mean_f1": value, "band": "",
                         "benefit": "", "ci_low": "", "ci_high": ""})
    ax1.set_title("Copying from a relative, by how the relative is picked",
                  fontsize=9.5, loc="left")
    panel_letter(ax1, "a")

    # ---- right: the benefit of choosing, against how much choice there is
    xs, ben, los, his, ns, band_labels = [], [], [], [], [], []
    for k, (lo, hi, lab) in enumerate(BANDS):
        sub = [r for r in rows if lo <= int(r["n_family_in_train"]) <= hi]
        if not sub:
            continue
        near = {r["rna_id"]: float(r["f_F1_family_only"]) for r in sub}
        rand = {r["rna_id"]: float(r["f_F4_family_random_exact"]) for r in sub}
        ns.append(len(sub))
        band_labels.append(lab)
        if lo == hi == 1:
            xs.append(k), ben.append(0.0), los.append(0.0), his.append(0.0)
            out_rows.append({"panel": "B", "condition": "nearest - random",
                             "n": len(sub), "mean_f1": "", "band": lab,
                             "benefit": "no_choice_exists",
                             "ci_low": "", "ci_high": ""})
            continue
        d = paired_difference(near, rand, clusters, n_boot=10000)
        xs.append(k), ben.append(d["diff"])
        los.append(d["diff"] - d["ci_low"]), his.append(d["ci_high"] - d["diff"])
        out_rows.append({"panel": "B", "condition": "nearest - random",
                         "n": len(sub), "mean_f1": "", "band": lab,
                         "benefit": round(d["diff"], 6),
                         "ci_low": round(d["ci_low"], 6),
                         "ci_high": round(d["ci_high"], 6)})

    ax2.axhline(0, color=INK, lw=0.8, zorder=2)
    live = [i for i, lab in enumerate(band_labels) if lab != "1"]
    ax2.errorbar([xs[i] for i in live], [ben[i] for i in live],
                 yerr=[[los[i] for i in live], [his[i] for i in live]],
                 fmt="o", ms=7, color=ROLE["transfer"], ecolor=INK_SECONDARY,
                 elinewidth=1, capsize=3, zorder=4,
                 label="gain from picking the nearest")
    # The single-candidate band is marked, not scored.
    dead = [i for i, lab in enumerate(band_labels) if lab == "1"]
    for i in dead:
        ax2.scatter([xs[i]], [0.0], s=46, facecolor="white", zorder=4,
                    edgecolor=INK_SECONDARY, linewidth=1.2)
        ax2.annotate("no choice\nto make", (xs[i], 0.0), (xs[i] + 0.12, 0.055),
                     fontsize=7.5, color=INK_SECONDARY,
                     arrowprops=dict(arrowstyle="-", color=INK_SECONDARY, lw=0.8))
    ax2.set_xticks(xs)
    ax2.set_xticklabels([f"{lab}\nn={n}" for lab, n in zip(band_labels, ns)],
                        fontsize=8)
    ax2.set_xlabel("same-family RNAs available in the training set")
    ax2.set_ylabel("F1 gained by picking the nearest\nrather than a random one")
    ax2.set_title("The bigger the family, the more the search is worth",
                  fontsize=9.5, loc="left")
    panel_letter(ax2, "b")

    fig.tight_layout()
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(f"wrote {out}")

    dp = pathlib.Path(args.out_data)
    dp.parent.mkdir(parents=True, exist_ok=True)
    with dp.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(out_rows)
    print(f"wrote {dp}")


if __name__ == "__main__":
    main()
