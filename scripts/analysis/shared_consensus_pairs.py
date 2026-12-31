#!/usr/bin/env python3
"""Of the pairs transfer gets right, how many did both sides inherit?

The projection test establishes that bpRNA's Rfam-derived reference structures
reproduce as projections of a family consensus structure.  The question that
follows is about the baseline rather than the labels: when structure transfer
copies a template's structure onto a test RNA and the copied pair turns out to
be correct, is that pair one that *both* the test RNA's reference and the
template's reference inherited from the same consensus?

Three states are distinguished and never merged:

  shared_consensus   the pair is in the test RNA's reference, in the template's
                     reference, and in the consensus projection of both, and
                     both RNAs were assigned the same family
  other_origin       the pair is correct but at least one side's reference does
                     not contain it as a projected pair
  untraceable        one side could not be aligned to a 12.2 model, or its
                     family is absent from 12.2, so no statement is possible

Both denominators are reported, as the plan requires: the share of all correct
transferred pairs, and the share of those whose origin could be traced at all.

What this does not show.  The figure errs in both directions at once, so it is
not a bound of either kind, and calling it one would be wrong.

It overcounts because a pair that is genuinely conserved across the family
projects on both sides whether or not the annotation was generated that way, so
agreement is consistent with a shared origin rather than proof of one; and
because being assigned the same family in Rfam 15.2 today is not evidence that
bpRNA assigned the same family in 12.2.

It undercounts because the alignment is ours, not theirs.  bpRNA used the
alignments Rfam supplied; we rebuild the model and realign, so a pair that
really did come from one consensus column can land in different columns on the
two sides and be missed.  It also undercounts by construction wherever a side
is not Rfam-derived or its family is absent from 12.2, which is why the
traceable denominator is reported next to the full one.

Usage:
    python scripts/analysis/shared_consensus_pairs.py \
        --predictions results/predictions/TS0_from_TR0.tsv.gz \
        --test TS0 --train TR0 \
        --test-provenance results/tables/consensus_provenance_TS0.tsv \
        --train-provenance results/tables/consensus_provenance_TR0.tsv \
        --test-rfam results/tables/rfam/rfam_TS0.tsv \
        --train-rfam results/tables/rfam/rfam_TR0.tsv \
        --seed /data/rba5/raw/rfam12.2/Rfam.seed.gz \
        --out results/tables/shared_consensus_pairs_TS0.tsv
"""
from __future__ import annotations

import argparse
import csv
import gzip
import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from rba5 import datasets as ds  # noqa: E402
from rba5.stats import cluster_bootstrap_ratio  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from consensus_provenance import (cmalign_one, parse_ss_cons,  # noqa: E402
                                  project, read_seed_blocks)

BASELINE = "B1f_transfer_filtered"


def read_rfam(path: str) -> dict[str, str]:
    return {r["rna_id"]: r["rfam_acc"]
            for r in csv.DictReader(open(path), delimiter="\t")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--test-rfam", required=True)
    ap.add_argument("--train-rfam", required=True)
    ap.add_argument("--seed", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    test, train = ds.load(args.test), ds.load(args.train)
    test_fam, train_fam = read_rfam(args.test_rfam), read_rfam(args.train_rfam)

    # Which template each test RNA was given, and which pairs were copied.
    used: dict[str, tuple[str, set]] = {}
    with gzip.open(args.predictions, "rt", newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if r["method"] != BASELINE or not r["nn_template"]:
                continue
            pairs = {tuple(int(x) for x in p.split("-"))
                     for p in r["pairs"].split(",") if p}
            used[r["rna_id"]] = (r["nn_template"], pairs)
    print(f"{len(used)} test RNAs with a retrieved template", flush=True)

    seed_blocks = read_seed_blocks(pathlib.Path(args.seed))

    # Project both sides, family by family, so each model is built once.
    needed: dict[str, set[str]] = {}
    for qid, (tid, _) in used.items():
        f = test_fam.get(qid, "unknown")
        if f != "unknown" and f == train_fam.get(tid, "unknown"):
            needed.setdefault(f, set()).update({("q", qid), ("t", tid)})

    proj: dict[str, set] = {}
    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td)
        for n, (f, members) in enumerate(sorted(needed.items()), 1):
            seqs = {}
            for side, rid in members:
                seqs[rid] = (test if side == "q" else train)[rid].seq
            got = cmalign_one(seed_blocks, f, seqs, tmp)
            if got is None:
                continue
            aligned, ss = got
            cons = parse_ss_cons(ss)
            for rid in seqs:
                if rid in aligned:
                    proj[rid] = project(aligned[rid], cons, len(ss))
            if n % 50 == 0:
                print(f"  {n}/{len(needed)} families", flush=True)

    rows = []
    for qid, (tid, copied) in sorted(used.items()):
        qref = {tuple(p) for p in test[qid].pairs}
        tref = {tuple(p) for p in train[tid].pairs}
        correct = copied & qref
        same_family = (test_fam.get(qid, "unknown") != "unknown"
                       and test_fam.get(qid) == train_fam.get(tid, "x"))
        traceable = same_family and qid in proj and tid in proj
        if traceable:
            shared = correct & proj[qid] & tref & proj[tid]
        else:
            shared = set()
        rows.append({
            "rna_id": qid, "template_id": tid,
            "rfam_acc": test_fam.get(qid, "unknown"),
            "same_family": same_family, "traceable": traceable,
            "n_copied": len(copied), "n_correct": len(correct),
            "n_shared_consensus": len(shared),
            "n_other_origin": len(correct) - len(shared) if traceable else "",
            "n_untraceable_correct": 0 if traceable else len(correct),
        })

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)

    tot_correct = sum(r["n_correct"] for r in rows)
    tot_shared = sum(r["n_shared_consensus"] for r in rows)
    tr = [r for r in rows if r["traceable"]]
    tr_correct = sum(r["n_correct"] for r in tr)
    clusters = [r["rfam_acc"] for r in rows]
    print(f"\n{len(rows)} test RNAs, {len(tr)} with both sides traceable")
    print(f"correctly transferred pairs: {tot_correct:,}")
    print(f"  of which same consensus column pair on both sides: {tot_shared:,}")
    print(f"  share of ALL correct transferred pairs:        "
          f"{tot_shared / tot_correct:.4f}")
    if tr_correct:
        print(f"  share of TRACEABLE correct transferred pairs: "
              f"{tot_shared / tr_correct:.4f}  (denominator {tr_correct:,})")
    p, lo, hi = cluster_bootstrap_ratio(
        [r["n_shared_consensus"] for r in rows],
        [r["n_correct"] for r in rows], clusters)
    print(f"  cluster bootstrap on all correct pairs: {p:.4f} [{lo:.4f}, {hi:.4f}]")
    print("\nNot a bound in either direction: it overcounts because a "
          "genuinely conserved pair projects on both sides too, and "
          "undercounts because our realignment can place a truly shared pair "
          "in different columns on the two sides.")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
