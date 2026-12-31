#!/usr/bin/env python3
"""The three estimands of the removal experiment, per condition.

Taking the test set's relatives out of the training data and watching the
score fall measures two things at once: the relatives are gone, and the
training set is smaller.  With a control arm that removes the same number of
training RNAs without regard to relatedness, the two separate:

    Total drop         F(A)  - F(B)
    Data-size effect   F(A)  - F(C2)
    Relative removal   F(C2) - F(B)     <- what the experiment is for

C2 is the primary control, matched on source database, length decile and GC
bin.  C1 removes uniformly at random and is reported beside it as a
sensitivity analysis, never pooled with it.

The arm and condition are derived from each variant list's name with the same
parser the training script uses, rather than read from columns, so rows
written before those columns existed are summarised identically.

Usage:
    python scripts/ablation/summarize_removal.py \
        --results /data/rba5/ablation/runs/ablation_results.tsv \
        --variants /data/rba5/ablation/TR0_TS0/variants.tsv \
        --out results/tables/removal_estimands.tsv
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import pathlib
import statistics

_spec = importlib.util.spec_from_file_location(
    "train_mxfold2_variants",
    pathlib.Path(__file__).resolve().parent / "train_mxfold2_variants.py")
_tmv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_tmv)
parse_variant = _tmv.parse_variant

ORDER = ["E3_id80", "E4_id70", "E5_id60", "E6_family", "E7b_family_or_clan", "E7_clan"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="/data/rba5/ablation/runs/ablation_results.tsv")
    ap.add_argument("--variants", default="/data/rba5/ablation/TR0_TS0/variants.tsv")
    ap.add_argument("--out", default="results/tables/removal_estimands.tsv")
    args = ap.parse_args()

    built = {}
    if pathlib.Path(args.variants).exists():
        built = {r["condition"]: r
                 for r in csv.DictReader(open(args.variants), delimiter="\t")}

    runs: dict[tuple[str, str], list[float]] = {}
    seeds: dict[tuple[str, str], set] = {}
    for r in csv.DictReader(open(args.results), delimiter="\t"):
        if not r["status"].startswith("ok"):
            continue
        ident = parse_variant(r["condition"])
        key = (ident["condition"], ident["arm"])
        runs.setdefault(key, []).append(float(r["f"]))
        seeds.setdefault(key, set()).add((ident["removal_seed"], r["seed"]))

    full = runs.get(("E0_full", "A"))
    if not full:
        raise SystemExit("no successful full-training-set run; nothing to compare against")
    f_a = statistics.fmean(full)

    def fmt(vals):
        if not vals:
            return "", "", ""
        sd = round(statistics.stdev(vals), 6) if len(vals) > 1 else ""
        return round(statistics.fmean(vals), 6), len(vals), sd

    rows = []
    for cond in ORDER:
        b, c2, c1 = runs.get((cond, "B")), runs.get((cond, "C2")), runs.get((cond, "C1"))
        if not b:
            continue
        f_b, n_b, sd_b = fmt(b)
        f_c2, n_c2, sd_c2 = fmt(c2)
        f_c1, n_c1, sd_c1 = fmt(c1)
        row = {
            "condition": cond,
            "n_removed": built.get(cond, {}).get("n_removed", ""),
            "f_A_full": round(f_a, 6), "n_runs_A": len(full),
            "f_B_removed": f_b, "n_runs_B": n_b, "sd_B": sd_b,
            "f_C2_matched": f_c2, "n_runs_C2": n_c2, "sd_C2": sd_c2,
            "n_removal_seeds_C2": len({s for s, _ in seeds.get((cond, "C2"), set())}),
            "f_C1_uniform": f_c1, "n_runs_C1": n_c1, "sd_C1": sd_c1,
            "total_drop_A_minus_B": round(f_a - f_b, 6),
            "data_size_effect_A_minus_C2": round(f_a - f_c2, 6) if c2 else "",
            "relative_removal_C2_minus_B": round(f_c2 - f_b, 6) if c2 else "",
            "sensitivity_C1_minus_B": round(f_c1 - f_b, 6) if c1 else "",
        }
        # Whether the contrast can carry a conclusion at all, stated per row:
        # one run an arm cannot give a spread, and a C2 spread as large as the
        # C2-B gap means the gap is not resolved by the runs in hand.
        if c2 and len(c2) > 1 and sd_c2 != "":
            row["gap_exceeds_control_sd"] = abs(f_c2 - f_b) > sd_c2
        else:
            row["gap_exceeds_control_sd"] = ""
        rows.append(row)

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with out.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
            w.writeheader()
            w.writerows(rows)

    print(f"full training set (arm A): F = {f_a:.6f} over {len(full)} run(s)\n")
    for r in rows:
        print(f"{r['condition']}  ({r['n_removed']} of 10814 removed)")
        print(f"  A  full                {r['f_A_full']:.6f}")
        for arm, f, n, sd in (("C2 matched random  ", r["f_C2_matched"], r["n_runs_C2"], r["sd_C2"]),
                              ("C1 uniform random  ", r["f_C1_uniform"], r["n_runs_C1"], r["sd_C1"]),
                              ("B  relatives removed", r["f_B_removed"], r["n_runs_B"], r["sd_B"])):
            if f == "":
                print(f"  {arm} --        not run")
            else:
                print(f"  {arm} {f:.6f}  ({n} run(s)" + (f", sd {sd}" if sd != "" else "") + ")")
        print(f"    total drop        A - B  = {r['total_drop_A_minus_B']:+.6f}")
        if r["data_size_effect_A_minus_C2"] != "":
            print(f"    data-size effect  A - C2 = {r['data_size_effect_A_minus_C2']:+.6f}")
            print(f"    relative removal  C2 - B = {r['relative_removal_C2_minus_B']:+.6f}")
        if r["sensitivity_C1_minus_B"] != "":
            print(f"    sensitivity       C1 - B = {r['sensitivity_C1_minus_B']:+.6f}")
        if r["gap_exceeds_control_sd"] is False:
            print("    the control arm's own spread is at least as large as this "
                  "gap: not resolved by the runs in hand")
        print()
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
