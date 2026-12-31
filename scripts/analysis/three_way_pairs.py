#!/usr/bin/env python3
"""What does the model get right that neither transfer nor thermodynamics does?

The two-way decomposition asked which base pairs a model contributes over
structure transfer.  That is too generous a question, because some of the pairs
transfer misses are ones a thermodynamic fold would have found anyway.  The
sharper quantity takes both baselines away at once:

    G n M \\ (N u R)

the reference pairs the model recovers that neither 1-NN structure transfer nor
RNAfold produced.  Expressed as rates, with the project's ratio-of-sums
convention and NA for a zero denominator:

    unique recovery   = |(G n M) \\ (N u R)| / |G \\ (N u R)|
    unique precision  = |(G n M) \\ (N u R)| / |M \\ (N u R)|
    unique contribution = |(G n M) \\ (N u R)| / |G|

The same three are computed for N and for R in place of M, so the question is
asked symmetrically and no method is privileged by the arithmetic.  Pairs the
model introduces that are wrong and that neither baseline proposed are counted
the same way, because a method that contributes uniquely also errs uniquely and
reporting only the first half would flatter it.

Set operations are exact: a pair is the same pair only at identical
coordinates, never within a shift tolerance.

Usage:
    python scripts/analysis/three_way_pairs.py \
        --test TS0 --predictions results/predictions/TS0_from_TR0.tsv.gz \
        --model-name MXfold2 --model-bpseq-dir /data/rba5/rerun/mxfold2_TR0/TS0_bpseq \
        --clusters results/tables/clusters_TS0_rfam.tsv \
        --out results/plot_data/three_way_pairs_TS0_MXfold2.tsv
"""
from __future__ import annotations

import argparse
import csv
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from rba5 import datasets as ds  # noqa: E402
from rba5.stats import cluster_bootstrap_ratio  # noqa: E402

TRANSFER = "B1f_transfer_filtered"
FOLD = "B0_RNAfold"
CANONICAL = {("A", "U"), ("U", "A"), ("G", "C"), ("C", "G"),
             ("G", "U"), ("U", "G")}


def pair_attributes(pairs: set, seq: str, ref: set) -> dict:
    """Per-pair properties used to stratify the decomposition.

    helix_length is the length of the stacked run the pair belongs to -- the
    chain of pairs (i+1, j-1), (i+2, j-2) ... containing it -- so an isolated
    pair and one in the middle of a long stem can be told apart.  A pair is
    counted as crossing (pseudoknotted) if some other *reference* pair
    interleaves with it; the reference is used as the frame of reference for
    every method, so the label of a given coordinate pair does not change
    depending on which method emitted it.
    """
    out = {}
    for i, j in pairs:
        n = 1
        a, b = i - 1, j + 1
        while (a, b) in pairs:
            n += 1
            a, b = a - 1, b + 1
        a, b = i + 1, j - 1
        while (a, b) in pairs:
            n += 1
            a, b = a + 1, b - 1
        crossing = any(k < i < m < j or i < k < j < m for k, m in ref)
        bases = ("", "")
        if 1 <= i <= len(seq) and 1 <= j <= len(seq):
            bases = (seq[i - 1].upper(), seq[j - 1].upper())
        out[(i, j)] = {
            "distance": j - i,
            "helix_length": n,
            "crossing": crossing,
            "canonical": bases in CANONICAL,
        }
    return out


def parse_pairs(v) -> set[tuple[int, int]]:
    if not isinstance(v, str) or not v.strip():
        return set()
    out = set()
    for p in v.split(","):
        a, b = p.split("-")
        out.add((int(a), int(b)))
    return out


def read_bpseq(path: pathlib.Path) -> set[tuple[int, int]]:
    pairs = set()
    for line in path.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        f = line.split()
        if len(f) < 3:
            continue
        i, j = int(f[0]), int(f[2])
        if j and i < j:
            pairs.add((i, j))
    return pairs


def rates(num, den_recovery, den_precision, n_ref, clusters):
    """Ratio-of-sums rates with cluster bootstrap intervals; NA on zero denominator."""
    out = {}
    for label, den in (("recovery", den_recovery), ("precision", den_precision),
                       ("contribution", n_ref)):
        if sum(den) == 0:
            out[label] = ("NA", "NA", "NA", 0)
            continue
        p, lo, hi = cluster_bootstrap_ratio(num, den, clusters)
        out[label] = (round(p, 4), round(lo, 4), round(hi, 4), sum(den))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--model-bpseq-dir", required=True)
    ap.add_argument("--clusters", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pairs-out", default="",
                    help="optional TSV.gz of every reference pair with its "
                         "attributes and which methods found it")
    args = ap.parse_args()

    import pandas as pd

    test = ds.load(args.test)
    df = pd.read_csv(args.predictions, sep="\t")
    pred = {
        m: {r.rna_id: parse_pairs(r.pairs) for r in df[df.method == m].itertuples()}
        for m in (TRANSFER, FOLD)
    }
    bpdir = pathlib.Path(args.model_bpseq_dir)
    clusters = {
        r["rna_id"]: r["cluster_id"]
        for r in csv.DictReader(open(args.clusters), delimiter="\t")
    }

    rows: list[dict] = []
    pair_rows: list[dict] = []
    for rid in sorted(test):
        f = bpdir / f"{rid}.bpseq"
        if not f.exists():
            continue
        G = set(map(tuple, test[rid].pairs))
        M = read_bpseq(f)
        N = pred[TRANSFER].get(rid, set())
        R = pred[FOLD].get(rid, set())
        both = N | R
        row = {
            "rna_id": rid, "cluster": clusters.get(rid, rid),
            "length": test[rid].length, "n_ref": len(G),
            "n_model": len(M), "n_transfer": len(N), "n_fold": len(R),
            "n_ref_missed_by_both": len(G - both),
            "n_ref_found_by_both_union": len(G & both),
        }
        # Each method's unique contribution, against the other two.
        for name, P, others in (
            ("model", M, N | R),
            ("transfer", N, M | R),
            ("fold", R, M | N),
        ):
            row[f"{name}_unique_correct"] = len((G & P) - others)
            row[f"{name}_ref_missed_by_others"] = len(G - others)
            row[f"{name}_novel_total"] = len(P - others)
            row[f"{name}_novel_wrong"] = len((P - others) - G)
        rows.append(row)

        if args.pairs_out:
            attrs = pair_attributes(G | M | N | R, test[rid].seq, G)
            for pr in sorted(G | M | N | R):
                a = attrs[pr]
                pair_rows.append({
                    "rna_id": rid, "cluster": clusters.get(rid, rid),
                    "i": pr[0], "j": pr[1], "distance": a["distance"],
                    "helix_length": a["helix_length"],
                    "crossing": a["crossing"], "canonical": a["canonical"],
                    "in_reference": pr in G, "found_by_model": pr in M,
                    "found_by_transfer": pr in N, "found_by_fold": pr in R,
                })

    outp = pathlib.Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    with outp.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {outp} ({len(rows)} sequences)\n")
    if args.pairs_out:
        import gzip
        pp = pathlib.Path(args.pairs_out)
        pp.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(pp, "wt", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(pair_rows[0]), delimiter="\t")
            w.writeheader()
            w.writerows(pair_rows)
        print(f"wrote {pp} ({len(pair_rows)} pairs)\n")

    cl = [r["cluster"] for r in rows]
    tot_ref = sum(r["n_ref"] for r in rows)
    print(f"{len(rows)} sequences, {tot_ref:,} reference pairs, "
          f"{len(set(cl))} clusters")
    print(f"reference pairs neither transfer nor RNAfold found: "
          f"{sum(r['n_ref_missed_by_both'] for r in rows):,}\n")

    names = {"model": args.model_name, "transfer": "1-NN transfer", "fold": "RNAfold"}
    print(f"{'method':<16}{'unique correct':>15}{'recovery':>26}{'precision':>26}")
    for key, label in names.items():
        num = [r[f"{key}_unique_correct"] for r in rows]
        rr = rates(num,
                   [r[f"{key}_ref_missed_by_others"] for r in rows],
                   [r[f"{key}_novel_total"] for r in rows],
                   [r["n_ref"] for r in rows], cl)
        def fmt(t):
            return "NA" if t[0] == "NA" else f"{t[0]:.4f} [{t[1]:.4f}, {t[2]:.4f}]"
        print(f"{label:<16}{sum(num):>15,}{fmt(rr['recovery']):>26}{fmt(rr['precision']):>26}")
    print()
    for key, label in names.items():
        num = [r[f"{key}_unique_correct"] for r in rows]
        rr = rates(num, [r[f"{key}_ref_missed_by_others"] for r in rows],
                   [r[f"{key}_novel_total"] for r in rows], [r["n_ref"] for r in rows], cl)
        wrong = sum(r[f"{key}_novel_wrong"] for r in rows)
        tot = sum(r[f"{key}_novel_total"] for r in rows)
        c = rr["contribution"]
        print(f"{label:<16} contribution of all reference pairs: "
              f"{'NA' if c[0]=='NA' else f'{c[0]:.4f} [{c[1]:.4f}, {c[2]:.4f}]'}"
              f"   pairs only it proposed: {tot:,}, of which wrong: {wrong:,}")


if __name__ == "__main__":
    main()
