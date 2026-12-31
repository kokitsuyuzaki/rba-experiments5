#!/usr/bin/env python3
"""Paired contrasts and strata for the pairs only one method gets right.

three_way_pairs.py reports each method's unique correct pairs and the rate it
recovers them at.  Two questions it leaves open, both asked of the bpRNA-new
result where RNAfold's unique correct pairs (10,123) outnumber the deep model's
(7,756):

  1. Is that difference real, or is it within what resampling families would
     move?  Comparing two totals says nothing about that; the contrast has to
     be paired within sequence and resampled by family cluster.
  2. Where does each method's unique contribution come from?  A method that
     only wins on sequences with no close relative in training is doing
     something different from one that wins everywhere.

Both are computed from the per-sequence table rather than by redoing the set
algebra.  Rates are ratios of sums within a stratum, with the same NA-on-zero
convention; the paired contrast is on per-sequence counts, which is the unit
the sequences are paired on.

A method's unique correct count is a deliberately severe statistic: it answers
"what is lost if this method is dropped", not "how good is this method".  It
compares emitted base pairs and says nothing about what any model learned
internally.

Usage:
    python scripts/analysis/unique_pairs_contrasts.py \
        --pairs results/plot_data/three_way_pairs_bpRNAnew_MXfold2.tsv \
        --similarity results/plot_data/similarity_bpRNAnew.tsv \
        --model-name MXfold2 \
        --out results/tables/unique_pairs_contrasts_bpRNAnew.tsv
"""
from __future__ import annotations

import argparse
import csv
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from rba5.stats import cluster_bootstrap_ratio, paired_difference  # noqa: E402

METHODS = ["model", "transfer", "fold"]


#: bpRNA ids name their source database (bpRNA_CRW_15639 -> CRW).  bpRNA-new
#: ids are GenBank accessions and name nothing, so the stratum is skipped
#: there rather than splitting the set into one level per sequence.
BPRNA_SOURCES = {"CRW", "RFAM", "RNP", "SPR", "SRP", "PDB", "tmRNA"}


def source_db(rna_id: str) -> str:
    parts = rna_id.split("_")
    if len(parts) > 2 and parts[0] == "bpRNA" and parts[1] in BPRNA_SOURCES:
        return parts[1]
    return "not a bpRNA-1m id"


def stratify(rows, similarity):
    """Label each sequence by the things that could explain a unique win."""
    out = {}
    for r in rows:
        i = r["rna_id"]
        s = similarity.get(i, {})
        ident = s.get("max_identity", "")
        try:
            ident = float(ident)
        except (TypeError, ValueError):
            ident = None
        fam = s.get("rfam_acc", "unknown")
        length = int(r["length"])
        out[i] = {
            "identity": ("unknown" if ident is None else
                         "<40%" if ident < 0.40 else
                         "40-60%" if ident < 0.60 else
                         "60-80%" if ident < 0.80 else ">=80%"),
            "family": "known" if fam not in ("unknown", "") else "unknown",
            "source_db": source_db(i),
            "length": "<=100 nt" if length <= 100 else
                      "101-200 nt" if length <= 200 else ">200 nt",
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--similarity", default="")
    ap.add_argument("--predictions", default="",
                    help="stored predictions .tsv.gz, to read retrieved identity from")
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=10_000)
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.pairs), delimiter="\t"))
    labels = {"model": args.model_name, "transfer": "1-NN transfer", "fold": "RNAfold"}
    similarity = {}
    if args.similarity and pathlib.Path(args.similarity).exists():
        similarity = {r["rna_id"]: r
                      for r in csv.DictReader(open(args.similarity), delimiter="\t")}
    elif args.predictions:
        # The stored predictions carry the retrieved neighbour's identity, so
        # the identity stratum does not need a separate similarity table.
        import gzip
        with gzip.open(args.predictions, "rt", newline="") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                if r["method"] == "B1f_transfer_filtered" and r["nn_identity"]:
                    similarity[r["rna_id"]] = {"max_identity": r["nn_identity"],
                                               "rfam_acc": "unknown"}
    strata = stratify(rows, similarity)
    clusters = {r["rna_id"]: r["cluster"] for r in rows}

    print(f"{len(rows)} sequences, {len({r['cluster'] for r in rows})} family clusters\n")

    # ---- 1. paired contrasts between methods ------------------------------
    print("paired difference in unique correct pairs per sequence "
          "(family cluster bootstrap):")
    out_rows = []
    for a in range(len(METHODS)):
        for b in range(a + 1, len(METHODS)):
            ka, kb = METHODS[a], METHODS[b]
            xa = {r["rna_id"]: int(r[f"{ka}_unique_correct"]) for r in rows}
            xb = {r["rna_id"]: int(r[f"{kb}_unique_correct"]) for r in rows}
            d = paired_difference(xa, xb, clusters, n_boot=args.n_boot)
            print(f"  {labels[ka]:<16} - {labels[kb]:<16} "
                  f"{d['diff']:+8.4f} [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}]  "
                  f"{'supported' if d['excludes_zero'] else 'not supported'}"
                  f"   totals {sum(xa.values()):,} vs {sum(xb.values()):,}"
                  f"   W/L/T {d['wins']}/{d['losses']}/{d['ties']}")
            out_rows.append({
                "kind": "paired_contrast", "a": labels[ka], "b": labels[kb],
                "stratum": "all", "n": d["n"], "n_cluster": d["n_cluster"],
                "total_a": sum(xa.values()), "total_b": sum(xb.values()),
                "mean_diff_per_sequence": round(d["diff"], 6),
                "ci_low": round(d["ci_low"], 6), "ci_high": round(d["ci_high"], 6),
                "supported": d["excludes_zero"],
                "wins": d["wins"], "losses": d["losses"], "ties": d["ties"],
            })

    # ---- 2. unique recovery within strata ---------------------------------
    for var in ("identity", "family", "source_db", "length"):
        levels = sorted({strata[r["rna_id"]][var] for r in rows})
        if len(levels) == 1 and levels[0] in ("unknown", "not a bpRNA-1m id"):
            print(f"\nunique recovery by {var}: not available for this test set "
                  f"({levels[0]}), skipped")
            continue
        if len(levels) > 12:
            print(f"\nunique recovery by {var}: {len(levels)} levels, too many "
                  f"to be a stratum here; skipped")
            continue
        print(f"\nunique recovery by {var}:")
        header = "".join(f"{labels[k]:>26}" for k in METHODS)
        print(f"  {'stratum':<12}{'n':>6}{header}")
        for lv in levels:
            sub = [r for r in rows if strata[r["rna_id"]][var] == lv]
            cl = [r["cluster"] for r in sub]
            cells = []
            for k in METHODS:
                num = [int(r[f"{k}_unique_correct"]) for r in sub]
                den = [int(r[f"{k}_ref_missed_by_others"]) for r in sub]
                if sum(den) == 0:
                    cells.append("NA")
                    out_rows.append({"kind": "unique_recovery", "a": labels[k],
                                     "b": "", "stratum": f"{var}={lv}",
                                     "n": len(sub), "n_cluster": len(set(cl)),
                                     "total_a": sum(num), "total_b": sum(den),
                                     "mean_diff_per_sequence": "NA"})
                    continue
                p, lo, hi = cluster_bootstrap_ratio(num, den, cl)
                cells.append(f"{p:.4f} [{lo:.4f}, {hi:.4f}]")
                out_rows.append({
                    "kind": "unique_recovery", "a": labels[k], "b": "",
                    "stratum": f"{var}={lv}", "n": len(sub),
                    "n_cluster": len(set(cl)), "total_a": sum(num),
                    "total_b": sum(den), "mean_diff_per_sequence": round(p, 6),
                    "ci_low": round(lo, 6), "ci_high": round(hi, 6),
                })
            print(f"  {lv:<12}{len(sub):>6}" + "".join(f"{c:>26}" for c in cells))

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in out_rows for k in r})
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, delimiter="\t")
        w.writeheader()
        w.writerows(out_rows)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
