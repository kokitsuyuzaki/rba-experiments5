#!/usr/bin/env python3
"""Performance against train-test similarity (Phase 7).

Joins, per test RNA: its maximum sequence identity to the training set, its
Rfam family and clan, the audited model's F, the baselines' F, and the
difference between them.  Writes the per-sequence table (the source data for
Figure 4) and a stratified summary with the count in every stratum, because a
stratum with eleven sequences should not be read as a trend.

The quantity of interest is not only how performance falls with similarity, but
how the model's *advantage over plain structure transfer* moves with it.

Usage:
    python scripts/analysis/similarity_dependence.py \
        --predictions results/predictions/TS0_from_TR0.tsv.gz \
        --rerun MXfold2=/data/rba5/rerun/mxfold2_TR0/TS0.result \
        --rfam results/tables/rfam/rfam_TS0.tsv \
        --test TS0 --train TR0 \
        --out-per-seq results/plot_data/similarity_TS0.tsv \
        --out-strata results/tables/similarity_strata_TS0.tsv
"""
from __future__ import annotations

import argparse
import csv
import gzip
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from rba5 import datasets as ds  # noqa: E402
from rba5.stats import cluster_bootstrap_ci  # noqa: E402

STRATA = [
    ("100", 1.0, 1.01),
    ("90-100", 0.90, 1.0),
    ("80-90", 0.80, 0.90),
    ("70-80", 0.70, 0.80),
    ("60-70", 0.60, 0.70),
    ("50-60", 0.50, 0.60),
    ("<50", -1.0, 0.50),
]
MODEL_METHODS = ["B1f_transfer_filtered", "B0_RNAfold", "B3_retrieval_or_fold", "B2_knn3"]


def stratum_of(identity: float) -> str:
    for label, lo, hi in STRATA:
        if lo <= identity < hi:
            return label
    return "NA"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--rerun", nargs="*", default=[], help="Name=/path/to/.result")
    ap.add_argument("--rfam", default="")
    ap.add_argument("--test", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--out-per-seq", required=True)
    ap.add_argument("--out-strata", required=True)
    args = ap.parse_args()

    data = ds.load(args.test)

    per_method: dict[str, dict[str, float]] = {}
    identity: dict[str, float] = {}
    opener = gzip.open if args.predictions.endswith(".gz") else open
    with opener(args.predictions, "rt") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if row["test_set"] != args.test:
                continue
            per_method.setdefault(row["method"], {})[row["rna_id"]] = float(row["f_mx"])
            if row["method"] == "B1f_transfer_filtered" and row["nn_identity"]:
                identity[row["rna_id"]] = float(row["nn_identity"])

    model_names = []
    for spec in args.rerun:
        name, path = spec.split("=", 1)
        model_names.append(name)
        cols = ["file", "length", "time", "score", "TP", "TN", "FP", "FN", "SEN", "PPV", "F", "MCC"]
        vals = {}
        with open(path) as fh:
            for row in csv.DictReader(fh, fieldnames=cols):
                vals[pathlib.Path(row["file"].strip()).stem] = float(row["F"])
        per_method[name] = vals

    fam: dict[str, tuple[str, str]] = {}
    if args.rfam:
        for row in csv.DictReader(open(args.rfam), delimiter="\t"):
            fam[row["rna_id"]] = (row["rfam_acc"], row["clan_acc"])

    methods = model_names + MODEL_METHODS
    rows_out = []
    for rid in sorted(data):
        if rid not in identity:
            continue
        rna = data[rid]
        rec = {
            "test_set": args.test, "train_set": args.train, "rna_id": rid,
            "length": rna.length, "gc": round(rna.gc, 4),
            "n_ref_pairs": len(rna.pairs),
            "paired_fraction": round(rna.paired_fraction(), 4),
            "max_identity": round(identity[rid], 6),
            "stratum": stratum_of(identity[rid]),
            "rfam_acc": fam.get(rid, ("unknown", "unknown"))[0],
            "clan_acc": fam.get(rid, ("unknown", "unknown"))[1],
        }
        for m in methods:
            rec[f"f_{m}"] = round(per_method.get(m, {}).get(rid, float("nan")), 6)
        for m in model_names:
            a = per_method.get(m, {}).get(rid, float("nan"))
            for b in MODEL_METHODS:
                v = per_method.get(b, {}).get(rid, float("nan"))
                rec[f"gain_{m}_over_{b}"] = round(a - v, 6) if not (math.isnan(a) or math.isnan(v)) else ""
        rows_out.append(rec)

    out1 = pathlib.Path(args.out_per_seq)
    out1.parent.mkdir(parents=True, exist_ok=True)
    with out1.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_out[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows_out)

    # stratified summary, with cluster bootstrap inside each stratum
    def cluster_of(r):
        return r["rfam_acc"] if r["rfam_acc"] not in ("unknown", "") else f"singleton:{r['rna_id']}"

    summary = []
    for label, _lo, _hi in STRATA + [("all", None, None)]:
        sel = rows_out if label == "all" else [r for r in rows_out if r["stratum"] == label]
        if not sel:
            summary.append({"test_set": args.test, "train_set": args.train, "stratum": label, "n": 0})
            continue
        clusters = [cluster_of(r) for r in sel]
        rec = {
            "test_set": args.test, "train_set": args.train, "stratum": label, "n": len(sel),
            "n_cluster": len(set(clusters)),
            "median_identity": round(sorted(r["max_identity"] for r in sel)[len(sel) // 2], 4),
            "median_length": sorted(r["length"] for r in sel)[len(sel) // 2],
        }
        for m in methods:
            vals = [r[f"f_{m}"] for r in sel]
            pt, lo, hi = cluster_bootstrap_ci(vals, clusters)
            rec[f"f_{m}"] = round(pt, 4)
            rec[f"f_{m}_ci"] = f"[{lo:.4f},{hi:.4f}]"
        for m in model_names:
            for b in MODEL_METHODS:
                vals = [r[f"gain_{m}_over_{b}"] for r in sel if r[f"gain_{m}_over_{b}"] != ""]
                if vals:
                    pt, lo, hi = cluster_bootstrap_ci(vals, clusters[: len(vals)])
                    rec[f"gain_{m}_over_{b}"] = round(pt, 4)
                    rec[f"gain_{m}_over_{b}_ci"] = f"[{lo:.4f},{hi:.4f}]"
        summary.append(rec)

    out2 = pathlib.Path(args.out_strata)
    with out2.open("w", newline="") as fh:
        keys = sorted({k for r in summary for k in r}, key=lambda k: (k != "test_set", k != "stratum", k))
        w = csv.DictWriter(fh, fieldnames=keys, delimiter="\t")
        w.writeheader()
        w.writerows(summary)
    print(f"wrote {out1} ({len(rows_out)} rows) and {out2}")


if __name__ == "__main__":
    main()
