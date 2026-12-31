#!/usr/bin/env python3
"""Figure 5: what removing relatives costs, against what removing data costs.

The experiment this figure exists for is the control, not the removal.  Taking
every training RNA above some identity to the test set away and watching the
score fall shows nothing on its own: the training set also got smaller, and a
smaller training set is worse for reasons that have nothing to do with
homology.  So each removal condition is paired with an arm that takes away the
same number of training RNAs at random.  The distance from the full model to
the random-removal arm is the cost of having less data; the distance from the
random-removal arm to the removal arm is what removing the relatives actually
cost.

There are two control arms and they are not interchangeable.  C2 draws its
replacement RNAs matched on source database, length decile and GC bin, and is
the primary control; C1 draws them uniformly at random and is the sensitivity
analysis.  They used to be averaged together under a single arm "C", which
mixes a matched contrast with an unmatched one.

Panel (a) plots the levels per condition.  Panel (b) plots the decomposition
directly, so the two costs can be read off and compared.
Writes results/plot_data/figure5_removal.tsv.
"""
from __future__ import annotations

import argparse
import importlib.util
import pathlib
import sys

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from rba5.viz import GRID, SERIES, INK, INK_SECONDARY, panel_letter, use_style  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "train_mxfold2_variants",
    pathlib.Path(__file__).resolve().parents[1] / "ablation" / "train_mxfold2_variants.py")
_tmv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_tmv)
parse_variant = _tmv.parse_variant

LABEL = {
    "E4_id70": "≥ 70% identity",
    "E5_id60": "≥ 60% identity",
    "E6_family": "same Rfam family",
    "E7_clan": "same Rfam clan",
    "E7b_family_or_clan": "same family or clan",
}
ORDER = ["E4_id70", "E5_id60", "E6_family", "E7b_family_or_clan", "E7_clan"]
PRIMARY_CONTROL = "C2"  # matched on source DB, length and GC; C1 is sensitivity


def load(path: pathlib.Path) -> pd.DataFrame:
    d = pd.read_csv(path, sep="\t")
    # "ok;reused_from_legacy" marks a run whose training list was verified
    # byte-identical before and after the control-arm fix, so its result still
    # stands.  An exact match on "ok" silently dropped those rows, which on
    # this table meant dropping the full-training-set arm the figure is
    # measured against.
    d = d[d.status.str.startswith("ok")].copy()
    # The arm and the removal seed come from the one parser the training
    # script uses, so the figure cannot disagree with the runs about which arm
    # a result belongs to.  C1 and C2 stay distinct.
    ident = d.condition.apply(lambda s: pd.Series(parse_variant(s)))
    d["cond"] = ident["condition"]
    d["arm"] = ident["arm"]
    d["removal_seed"] = ident["removal_seed"]
    return d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="/data/rba5/ablation/runs/ablation_results.tsv")
    ap.add_argument("--out", default="results/figures/figure5_removal.pdf")
    ap.add_argument("--plot-data", default="results/plot_data/figure5_removal.tsv")
    args = ap.parse_args()

    d = load(pathlib.Path(args.results))
    if d.empty:
        sys.exit("no successful runs in " + args.results)
    full = d[d.cond == "E0_full"].f
    if full.empty:
        sys.exit("the E0_full arm has no successful run; the figure needs it")
    f_full, full_sd = full.mean(), full.std(ddof=1) if len(full) > 1 else float("nan")

    rows = []
    for cond in ORDER:
        sub = d[d.cond == cond]
        b = sub[sub.arm == "B"].f
        c2 = sub[sub.arm == PRIMARY_CONTROL].f
        c1 = sub[sub.arm == "C1"].f
        if b.empty or c2.empty:
            continue
        brow = sub[sub.arm == "B"].iloc[0]
        # n_removed comes from the variants table, carried through the results
        # file.  It used to be read off n_train, which is the number of RNAs
        # that remain -- the complement of what the column claimed to hold.
        n_removed = brow.get("n_removed", "")
        rows.append({
            "condition": cond, "label": LABEL[cond],
            "n_removed": "" if pd.isna(n_removed) else int(n_removed),
            "n_train_removal": int(brow.n_train),
            "f_full": round(f_full, 6),
            "f_removal": round(b.mean(), 6), "n_runs_removal": len(b),
            "f_random": round(c2.mean(), 6), "n_runs_random": len(c2),
            "control_arm": PRIMARY_CONTROL,
            "n_removal_seeds": sub[sub.arm == PRIMARY_CONTROL].removal_seed.nunique(),
            "sd_random": round(c2.std(ddof=1), 6) if len(c2) > 1 else float("nan"),
            # total drop, and its two parts, against the primary control
            "total_drop": round(f_full - b.mean(), 6),
            "cost_of_less_data": round(f_full - c2.mean(), 6),
            "cost_of_losing_relatives": round(c2.mean() - b.mean(), 6),
            # the unmatched control, reported beside it and never pooled with it
            "f_random_C1": round(c1.mean(), 6) if not c1.empty else "",
            "n_runs_random_C1": len(c1),
            "cost_of_losing_relatives_C1": (round(c1.mean() - b.mean(), 6)
                                            if not c1.empty else ""),
        })
    if not rows:
        sys.exit("no condition has both arms")
    t = pd.DataFrame(rows)
    # A condition whose removal set is most of the training data cannot have
    # its drop decomposed: a same-sized control removes most of the relatives
    # too, so the "cost of losing relatives" bar would be the difference
    # between two arms that barely differ.  At E6 that difference comes out
    # negative, which drawn as a bar reads as "losing relatives helped".  Such
    # conditions show their total drop and say why there is nothing else.
    N_TRAIN = 10814
    t["identified"] = t.n_removed / N_TRAIN < 0.50

    out = pathlib.Path(args.plot_data)
    out.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(out, sep="\t", index=False)

    use_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.6), width_ratios=[1.15, 1])
    x = range(len(t))

    ax1.axhline(f_full, color=INK_SECONDARY, lw=1, ls=(0, (4, 3)), zorder=1)
    ax1.annotate(f"full training set, F = {f_full:.3f}", (len(t) - 0.5, f_full),
                 xytext=(0, 5), textcoords="offset points", ha="right",
                 fontsize=8, color=INK_SECONDARY)
    ax1.scatter(x, t.f_random, s=46, color=SERIES["blue"], zorder=3,
                label=f"matched random removal ({PRIMARY_CONTROL})", marker="o")
    ax1.scatter(x, t.f_removal, s=52, color=SERIES["orange"], zorder=3,
                label="relatives removed", marker="s")
    for i, r in enumerate(rows):
        ax1.plot([i, i], [r["f_random"], r["f_removal"]], color=INK_SECONDARY,
                 lw=1, zorder=2)
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(t.label, rotation=18, ha="right")
    ax1.set_ylabel("F on TS0")
    ax1.legend(frameon=False, fontsize=8, loc="lower left")
    panel_letter(ax1, "a")

    w = 0.38
    ident = t.identified.values
    ax2.bar([i - w / 2 for i, k in zip(x, ident) if k],
            t.cost_of_less_data[ident], w,
            color=SERIES["blue"], label="cost of having less data")
    ax2.bar([i + w / 2 for i, k in zip(x, ident) if k],
            t.cost_of_losing_relatives[ident], w,
            color=SERIES["orange"], label="cost of losing the relatives")
    # Unidentified conditions: the total drop, undivided, in neutral grey.
    for i, k in zip(x, ident):
        if k:
            continue
        ax2.bar([i], [t.total_drop.values[i]], w * 2, color=GRID,
                edgecolor=INK_SECONDARY, lw=0.9, zorder=2,
                label="total drop; not separable" if i == list(x)[-1] or
                not any(ident[i + 1:]) else None)
        ax2.annotate("the control removes\nmost of the relatives too,\nso this "
                     "cannot be split",
                     (i, t.total_drop.values[i]), xytext=(0, -46),
                     textcoords="offset points", ha="center", va="top",
                     fontsize=7, color=INK_SECONDARY)
    ax2.axhline(0, color=INK, lw=0.8)
    ax2.set_xticks(list(x))
    ax2.set_xticklabels(t.label, rotation=18, ha="right")
    ax2.set_ylabel("drop in F")
    ax2.legend(frameon=False, fontsize=8)
    panel_letter(ax2, "b")

    fig.tight_layout()
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    print(t.to_string(index=False))
    print(f"\nwrote {args.out} and {out}")


if __name__ == "__main__":
    main()
