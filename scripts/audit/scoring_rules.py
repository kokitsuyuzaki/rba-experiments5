#!/usr/bin/env python3
"""How much of a published F1 is the scoring rule rather than the prediction?

The papers this project audits do not all measure the same thing by "F1", and
the differences are large enough to reorder a table on their own:

  exact            a predicted pair counts only at the reference's coordinates
  f1_strict        sincFold's: exact, but an empty reference against an empty
                   prediction scores 1.0 rather than 0
  relaxed          RiNALMo's ss_f1 default: a predicted pair counts if it sits
                   within one position of a reference pair, recall relaxing
                   the prediction and precision relaxing the reference
  mxfold2          MXfold2's: exact, with an undefined score charged as 0

Comparing a baseline against a published table therefore means scoring the
baseline with that paper's rule, not with ours.  This script scores the same
stored predictions under every rule at once, so the metric's contribution is
separated from the prediction's and a table's numbers can be checked for
comparability before anything is inserted into it.

The relaxed rule is reimplemented here from RiNALMo's ``_relax_ss`` over pair
sets rather than matrices -- a 4,381 nt RNA would need a 19-million-cell
matrix -- and a test asserts the two agree on random cases.

Usage:
    python scripts/audit/scoring_rules.py \
        --predictions results/predictions/TS0_from_TR0.tsv.gz \
        --test TS0 --rfam results/tables/rfam/rfam_TS0.tsv \
        --out results/tables/scoring_rules_TS0.tsv
"""
from __future__ import annotations

import argparse
import csv
import gzip
import pathlib
import statistics
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from rba5 import datasets as ds  # noqa: E402
from rba5.stats import paired_difference  # noqa: E402


def _f1(tp_p: int, n_pred: int, tp_r: int, n_ref: int) -> float:
    prec = tp_p / n_pred if n_pred else 0.0
    rec = tp_r / n_ref if n_ref else 0.0
    return 2 * prec * rec / (prec + rec) if prec + rec > 1e-5 else 0.0


def score_exact(pred: set, ref: set) -> float:
    tp = len(pred & ref)
    return _f1(tp, len(pred), tp, len(ref))


def score_f1_strict(pred: set, ref: set) -> float:
    """sincFold's rule: the empty-vs-empty case is a perfect score."""
    if not ref and not pred:
        return 1.0
    return score_exact(pred, ref)


def _neighbours(pairs: set) -> set:
    """Every pair within one position of one of ``pairs``, RiNALMo's relaxation.

    _relax_ss rolls the contact matrix by one in each direction and ORs the
    result in, which in pair terms is the pair itself plus the four pairs
    obtained by moving one end by one.
    """
    out = set(pairs)
    for i, j in pairs:
        out.update({(i, j - 1), (i, j + 1), (i - 1, j), (i + 1, j)})
    return out


def score_relaxed(pred: set, ref: set) -> float:
    """RiNALMo's ss_f1 with allow_flexible_pairings=True (its default).

    Asymmetric, as theirs is: recall compares the reference against a relaxed
    prediction, precision compares the prediction against a relaxed reference.
    """
    tp_r = len(ref & _neighbours(pred))
    tp_p = len(pred & _neighbours(ref))
    return _f1(tp_p, len(pred), tp_r, len(ref))


def score_mxfold2(pred: set, ref: set) -> float:
    """MXfold2's rule: exact, and an undefined score counts as 0."""
    return score_exact(pred, ref)


RULES = {
    "exact": score_exact,
    "f1_strict_sincfold": score_f1_strict,
    "relaxed_rinalmo": score_relaxed,
    "mxfold2": score_mxfold2,
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--rfam", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    test = ds.load(args.test)
    refs = {k: {tuple(p) for p in v.pairs} for k, v in test.items()}
    clusters = {r["rna_id"]: r["rfam_acc"]
                for r in csv.DictReader(open(args.rfam), delimiter="\t")}

    per: dict[str, dict[str, dict[str, float]]] = {}
    with gzip.open(args.predictions, "rt", newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            i = r["rna_id"]
            if i not in refs:
                continue
            pred = {tuple(int(x) for x in p.split("-"))
                    for p in r["pairs"].split(",") if p}
            for rule, fn in RULES.items():
                per.setdefault(r["method"], {}).setdefault(rule, {})[i] = fn(pred, refs[i])

    rows = []
    for method, by_rule in sorted(per.items()):
        row = {"method": method, "n": len(by_rule["exact"])}
        for rule in RULES:
            row[rule] = round(statistics.fmean(by_rule[rule].values()), 6)
        row["relaxed_minus_exact"] = round(row["relaxed_rinalmo"] - row["exact"], 6)
        row["strict_minus_exact"] = round(row["f1_strict_sincfold"] - row["exact"], 6)
        rows.append(row)

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)

    width = max(len(r["method"]) for r in rows)
    print(f"{'method':<{width}}  " + "  ".join(f"{r:>19}" for r in RULES))
    for r in sorted(rows, key=lambda r: -r["exact"]):
        print(f"{r['method']:<{width}}  "
              + "  ".join(f"{r[rule]:>19.6f}" for rule in RULES))

    print("\nhow far the relaxed rule moves each method, paired by sequence:")
    for method, by_rule in sorted(per.items()):
        ids = sorted(by_rule["exact"])
        d = paired_difference({i: by_rule["relaxed_rinalmo"][i] for i in ids},
                              {i: by_rule["exact"][i] for i in ids},
                              {i: clusters.get(i, "unknown") for i in ids},
                              n_boot=10_000)
        print(f"  {method:<24} {d['diff']:+.4f} [{d['ci_low']:+.4f}, "
              f"{d['ci_high']:+.4f}]")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
