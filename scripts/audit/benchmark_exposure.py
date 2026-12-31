#!/usr/bin/env python3
"""How much of a test set is already in its training set (Phase 4).

Reports the overlap levels of ``docs/analysis_plan.md`` §7 that can be measured
from sequences and reference structures alone:

  L1  the test sequence appears verbatim in the training set
  L1s the same, and with an identical reference structure  (category X1)
  L2  maximum global sequence identity to any training RNA
  L4  the test RNA's Rfam family also occurs in the training set
  L5  the same for its clan
  L6  maximum structure similarity, as post-alignment base-pair F1 against the
      training RNA that the retrieval picked

No inference is drawn here about what any model did with that overlap: a
sequence shared between the two sets is a property of the benchmark, which
several papers inherit from each other, and the plan is explicit that homology
on its own is not leakage (§7).  Only L1s -- the sequence and its reference
structure both present -- is recorded as direct label exposure.

Usage:
    python scripts/audit/benchmark_exposure.py \
        --test archiveII --train RNAStrAlign600-train \
        --neighbours results/tables/neighbours/archiveII_vs_RNAStrAlign600-train.tsv.gz \
        --subset /data/rba5/raw/ufold_gdrive/archiveII_ufold_ids.txt \
        --label "ArchiveII as released by UFold" \
        --out results/tables/benchmark_exposure.tsv
"""
from __future__ import annotations

import argparse
import csv
import gzip
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from rba5 import datasets as ds  # noqa: E402
from rba5.scoring import count_pairs  # noqa: E402
from rba5.similarity import align_global  # noqa: E402
from rba5.transfer import transfer_pairs  # noqa: E402


def read_rfam(path: str | None) -> dict[str, tuple[str, str]]:
    if not path or not pathlib.Path(path).exists():
        return {}
    return {r["rna_id"]: (r["rfam_acc"], r["clan_acc"])
            for r in csv.DictReader(open(path), delimiter="\t")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--neighbours", required=True)
    ap.add_argument("--subset", help="file of test ids, one per line; default is all")
    ap.add_argument("--label", default="")
    ap.add_argument("--test-rfam")
    ap.add_argument("--train-rfam")
    ap.add_argument("--out", default="results/tables/benchmark_exposure.tsv")
    args = ap.parse_args()

    test = ds.load(args.test)
    train = ds.load(args.train)
    if args.subset:
        keep = {l.strip() for l in open(args.subset) if l.strip()}
        missing = keep - set(test)
        if missing:
            raise SystemExit(f"{len(missing)} subset ids are not in {args.test}, "
                             f"e.g. {sorted(missing)[:3]}")
        test = {k: v for k, v in test.items() if k in keep}

    nn: dict[str, tuple[str, float]] = {}
    opener = gzip.open if args.neighbours.endswith(".gz") else open
    with opener(args.neighbours, "rt") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if int(row["rank"]) == 1 and row["query_id"] in test:
                nn[row["query_id"]] = (row["template_id"], float(row["identity"]))

    by_seq: dict[str, list[str]] = {}
    for k, v in train.items():
        by_seq.setdefault(v.seq, []).append(k)

    test_fam = read_rfam(args.test_rfam)
    train_fam = read_rfam(args.train_rfam)
    train_families = {f for f, _c in train_fam.values() if f != "unknown"}
    train_clans = {c for _f, c in train_fam.values() if c != "unknown"}

    n = len(test)
    l1 = l1s = l4 = l5 = 0
    fam_known = clan_known = 0
    identities, struct_f1 = [], []
    for rna_id, rna in test.items():
        twins = by_seq.get(rna.seq, [])
        if twins:
            l1 += 1
            if any(train[t].pairs == rna.pairs for t in twins):
                l1s += 1
        tmpl_id, ident = nn.get(rna_id, ("", float("nan")))
        identities.append(ident)
        if tmpl_id:
            tmpl = train[tmpl_id]
            aln = align_global(rna.seq, tmpl.seq)
            moved, _why = transfer_pairs(rna.seq, tmpl, alignment=aln,
                                         complementarity_filter=True)
            f1 = count_pairs(moved, rna.pairs, rule="exact").f1
            # an RNA with no reference pairs has no F1 to contribute; the plan
            # says a zero denominator is NA, not zero
            if f1 == f1:
                struct_f1.append(f1)
        fam, clan = test_fam.get(rna_id, ("unknown", "unknown"))
        if fam != "unknown":
            fam_known += 1
            if fam in train_families:
                l4 += 1
        if clan != "unknown":
            clan_known += 1
            if clan in train_clans:
                l5 += 1

    identities = [x for x in identities if x == x]
    identities.sort()
    struct_f1.sort()

    def q(xs, p):
        return round(xs[int(p * (len(xs) - 1))], 4) if xs else ""

    row = {
        "label": args.label or f"{args.test} vs {args.train}",
        "test_set": args.test, "train_set": args.train, "n_test": n,
        "L1_verbatim_in_training": l1,
        "L1_share": round(l1 / n, 4),
        "L1s_same_sequence_and_structure": l1s,
        "L1s_share": round(l1s / n, 4),
        "L2_identity_median": q(identities, 0.5),
        "L2_identity_mean": round(sum(identities) / len(identities), 4) if identities else "",
        "L2_at_least_0.95": sum(1 for x in identities if x >= 0.95),
        "L2_at_least_0.80": sum(1 for x in identities if x >= 0.80),
        "L4_family_in_training": l4 if test_fam and train_fam else "",
        "L4_denominator_family_known": fam_known if test_fam else "",
        "L5_clan_in_training": l5 if test_fam and train_fam else "",
        "L5_denominator_clan_known": clan_known if test_fam else "",
        "L6_transfer_structure_f1_median": q(struct_f1, 0.5),
        "L6_transfer_structure_f1_mean":
            round(sum(struct_f1) / len(struct_f1), 4) if struct_f1 else "",
    }

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    existing = []
    if out.exists():
        existing = [r for r in csv.DictReader(out.open(), delimiter="\t")
                    if r["label"] != row["label"]]
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row), delimiter="\t")
        w.writeheader()
        w.writerows([{k: r.get(k, "") for k in row} for r in existing] + [row])
    for k, v in row.items():
        print(f"{k:<36} {v}")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
