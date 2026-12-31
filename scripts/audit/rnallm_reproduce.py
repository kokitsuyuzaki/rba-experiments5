#!/usr/bin/env python
"""Tier C reproduction of Zablocki et al. 2025 (DOI 10.1093/bib/bbaf137).

Rescores the repository's published per-sequence predictions with the
repository's own ``f1_strict`` and compares the result against the score
tables the repository ships (``results/*/scores.csv`` and friends), which are
what the paper's figures are drawn from.

Two things this script deliberately does **not** do:

* It does not tune anything to make the published numbers come out.  The
  published aggregates are comparison targets.  If a number disagrees the
  disagreement is the finding.
* It does not pair reference and prediction rows by position.  The published
  notebook does that; this script joins on id and *also* reports whether the
  positional pairing would have agreed, so the audit tests the assumption
  instead of inheriting it.

Outputs
-------
``results/tables/rnallm/row_order_check.tsv``
    Per setting and method: whether split order and file order agree.
``results/tables/rnallm/per_sequence_<setting>.tsv``
    Per-sequence F1 for every method, joined on id.
``results/tables/rnallm/reproduction.tsv``
    Our aggregate beside the repository's shipped aggregate.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from rba5 import rnallm  # noqa: E402

OUT = ROOT / "results" / "tables" / "rnallm"

#: The score tables the repository ships, against which we check ourselves.
#: These hold one row per (RNA, method) with the paper's own F1 values.
SHIPPED = {
    "ArchiveII_kfold": ("ArchiveII_kfold/scores.csv", "LLM"),
    "ArchiveII_famfold": ("ArchiveII_famfold/all_famfold.csv", "LLM"),
    "PDB-RNA": ("PDB-RNA/scores.csv", "LLM"),
    "bpRNA_TS0": ("bpRNA/scores.csv", "LLM"),
    "bpRNA_new": ("bpRNA_new/scores.csv", "LLM"),
}


def shipped_scores(setting: str) -> pd.DataFrame | None:
    rel, col = SHIPPED[setting]
    path = rnallm.repo_root() / "results" / rel
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df = df.rename(columns={col: "llm", "F1": "f1"})
    return df


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", nargs="*", default=list(rnallm.SETTINGS))
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    order_rows: list[dict] = []
    repro_rows: list[dict] = []

    for setting in args.settings:
        cfg = rnallm.SETTINGS[setting]
        print(f"\n=== {setting}  (train: {cfg['train_rule']}) ===")

        # --- row-order check, the thing the published notebook assumes -----
        for llm in rnallm.LLMS:
            for fold in cfg["folds"]:
                test_ids, _ = rnallm.split_ids(setting, fold)
                try:
                    order_rows.append(rnallm.check_row_order(setting, llm, fold, test_ids))
                except FileNotFoundError as exc:
                    print(f"  missing predictions: {exc}")

        # --- per-sequence rescoring, joined on id --------------------------
        per_seq = {}
        for llm in rnallm.LLMS:
            try:
                s = rnallm.score_setting(setting, llm)
            except FileNotFoundError as exc:
                print(f"  skip {llm}: {exc}")
                continue
            per_seq[llm] = s
            print(f"  {rnallm.LLM_NAMES.get(llm, llm):>10}  n={len(s):5d}  "
                  f"mean F1={s.f1.mean():.9f}  median F1={s.f1.median():.9f}")

        if not per_seq:
            continue

        # Long table: one row per (RNA, method).
        long = pd.concat(
            [s.assign(llm=rnallm.LLM_NAMES.get(k, k)) for k, s in per_seq.items()],
            ignore_index=True,
        )
        long.to_csv(OUT / f"per_sequence_{setting}.tsv", sep="\t", index=False)

        # --- compare against the shipped aggregate -------------------------
        ship = shipped_scores(setting)
        for llm, s in per_seq.items():
            name = rnallm.LLM_NAMES.get(llm, llm)
            row = {
                "setting": setting,
                "method": name,
                "n": len(s),
                "our_mean_f1": round(s.f1.mean(), 9),
                "our_median_f1": round(s.f1.median(), 9),
            }
            if ship is not None and (ship.llm == name).any():
                t = ship[ship.llm == name]
                row["published_n"] = len(t)
                row["published_mean_f1"] = round(t.f1.mean(), 9)
                row["published_median_f1"] = round(t.f1.median(), 9)
                row["delta_mean"] = round(row["our_mean_f1"] - row["published_mean_f1"], 12)
                # The shipped tables are built in the notebook's own order, so
                # a per-row comparison is only meaningful once sorted; the
                # distribution is what the paper's figures show.
                row["mean_reproduced"] = abs(row["delta_mean"]) < 1e-9
            repro_rows.append(row)

    pd.DataFrame(order_rows).to_csv(OUT / "row_order_check.tsv", sep="\t", index=False)
    repro = pd.DataFrame(repro_rows)
    repro.to_csv(OUT / "reproduction.tsv", sep="\t", index=False)

    print("\n=== row order ===")
    od = pd.DataFrame(order_rows)
    if not od.empty:
        print(f"  checks: {len(od)}; order agrees: {int(od.same_order.sum())}; "
              f"id set agrees: {int(od.same_id_set.sum())}")
        bad = od[~od.same_order]
        if not bad.empty:
            print("  POSITIONAL PAIRING WOULD HAVE BEEN WRONG for:")
            print(bad.to_string(index=False))

    print("\n=== reproduction against the repository's own score tables ===")
    if "mean_reproduced" in repro.columns:
        ok = int(repro.mean_reproduced.fillna(False).sum())
        tot = int(repro.mean_reproduced.notna().sum())
        print(f"  means matching to 1e-9: {ok}/{tot}")
        off = repro[repro.mean_reproduced.notna() & ~repro.mean_reproduced.fillna(False)]
        if not off.empty:
            print(off[["setting", "method", "our_mean_f1", "published_mean_f1", "delta_mean"]].to_string(index=False))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
