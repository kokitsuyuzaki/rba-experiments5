#!/usr/bin/env python3
"""Which *kinds* of base pair does each method uniquely get right?

The sequence-level decomposition says how much each method contributes that
the others do not.  It cannot say what sort of pair that is.  A method whose
unique pairs are all short-range stacks inside long helices is doing something
different from one whose unique pairs are long-range or crossing, even at the
same recovery rate.

Each reference pair is classified by properties of the pair itself --- the
distance between its ends, the length of the stacked helix it belongs to,
whether another reference pair crosses it, and whether its bases can form a
canonical pair --- and the unique-recovery rate is recomputed within each
class.  The reference structure is the frame of reference for the crossing and
helix labels in every case, so a coordinate pair carries the same label
whichever method emitted it.

Rates are ratios of sums within a class, with cluster-bootstrap intervals and
NA where a denominator is zero. The denominator for a method is the reference
pairs of that class that the *other two* methods both missed, so the question
asked within a class is the same one asked overall.

Usage:
    python scripts/analysis/unique_pairs_by_pair_type.py \
        --pairs results/plot_data/three_way_pairlevel_bpRNAnew_MXfold2.tsv.gz \
        --model-name MXfold2 \
        --out results/tables/unique_pairs_by_type_bpRNAnew.tsv
"""
from __future__ import annotations

import argparse
import csv
import gzip
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from rba5.stats import cluster_bootstrap_ratio  # noqa: E402

METHODS = ["model", "transfer", "fold"]
COLUMN = {"model": "found_by_model", "transfer": "found_by_transfer",
          "fold": "found_by_fold"}


def classify(r: dict) -> dict[str, str]:
    d, h = int(r["distance"]), int(r["helix_length"])
    return {
        "distance": "<=12 nt" if d <= 12 else "13-30 nt" if d <= 30
                    else "31-100 nt" if d <= 100 else ">100 nt",
        "helix_length": "isolated" if h == 1 else "2-3 pairs" if h <= 3
                        else "4-6 pairs" if h <= 6 else ">=7 pairs",
        "crossing": "crossed by another pair" if r["crossing"] == "True"
                    else "not crossed",
        "canonical": "canonical" if r["canonical"] == "True"
                     else "non-canonical",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    labels = {"model": args.model_name, "transfer": "1-NN transfer",
              "fold": "RNAfold"}
    rows = []
    with gzip.open(args.pairs, "rt", newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if r["in_reference"] != "True":
                continue  # recovery is about reference pairs
            found = {m: r[COLUMN[m]] == "True" for m in METHODS}
            rows.append({"cluster": r["cluster"], "found": found,
                         **classify(r)})
    print(f"{len(rows):,} reference pairs, "
          f"{len({r['cluster'] for r in rows})} family clusters\n")

    out_rows = []
    for var in ("distance", "helix_length", "crossing", "canonical"):
        order = {"distance": ["<=12 nt", "13-30 nt", "31-100 nt", ">100 nt"],
                 "helix_length": ["isolated", "2-3 pairs", "4-6 pairs", ">=7 pairs"],
                 "crossing": ["not crossed", "crossed by another pair"],
                 "canonical": ["canonical", "non-canonical"]}[var]
        present = [lv for lv in order if any(r[var] == lv for r in rows)]
        if len(present) < 2:
            # Not a null result: the benchmark has only one class here.  Every
            # split audited is the "-canonicals" variant the papers themselves
            # distribute, from which non-canonical pairs and pseudoknots have
            # already been removed, so these two strata cannot be computed on
            # this data at all and are reported as not computable rather than
            # as a comparison that came out flat.
            print(f"unique recovery by {var}: not computable -- every reference "
                  f"pair in this benchmark is '{present[0] if present else 'n/a'}'. "
                  f"The published split is canonical-only, so the distinction "
                  f"does not exist in the data.\n")
            out_rows.append({
                "variable": var, "class": present[0] if present else "",
                "method": "", "n_ref_pairs_in_class": len(rows),
                "n_missed_by_other_two": "", "n_recovered_uniquely": "",
                "unique_recovery": "not_computable_single_class",
                "ci_low": "", "ci_high": "",
            })
            continue
        print(f"unique recovery by {var}:")
        print(f"  {'class':<24}{'ref pairs':>11}"
              + "".join(f"{labels[m]:>26}" for m in METHODS))
        for lv in order:
            sub = [r for r in rows if r[var] == lv]
            if not sub:
                continue
            cells = []
            for m in METHODS:
                others = [o for o in METHODS if o != m]
                # denominator: pairs of this class the other two both missed
                num, den, cl = [], [], []
                for r in sub:
                    missed = not any(r["found"][o] for o in others)
                    den.append(1 if missed else 0)
                    num.append(1 if (missed and r["found"][m]) else 0)
                    cl.append(r["cluster"])
                if sum(den) == 0:
                    cells.append("NA")
                    continue
                p, lo, hi = cluster_bootstrap_ratio(num, den, cl)
                cells.append(f"{p:.3f} [{lo:.3f}, {hi:.3f}]")
                out_rows.append({
                    "variable": var, "class": lv, "method": labels[m],
                    "n_ref_pairs_in_class": len(sub),
                    "n_missed_by_other_two": sum(den),
                    "n_recovered_uniquely": sum(num),
                    "unique_recovery": round(p, 6),
                    "ci_low": round(lo, 6), "ci_high": round(hi, 6),
                })
            print(f"  {lv:<24}{len(sub):>11,}" + "".join(f"{c:>26}" for c in cells))
        print()

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(out_rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
