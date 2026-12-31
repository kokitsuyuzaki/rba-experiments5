#!/usr/bin/env python3
"""Does structure transfer work better when both RNAs came from the same source?

bpRNA assembled its records from several databases, and the Rfam-derived ones
were annotated by projecting a family's consensus structure onto each member
sequence through an alignment (Danaee et al. 2018).  That is the same operation
structure transfer performs.  If the reference annotations themselves were made
by transfer, a transfer baseline may be scoring partly against its own method
rather than against an independent answer.

This script does not settle that.  It measures the pattern the hypothesis
predicts: transfer should do disproportionately well when the template and the
test RNA are both Rfam-derived, and the advantage should shrink when either
side comes from a database that annotated structures another way.

For every (training database, test database) pair it retrieves the best
template from that database alone and scores the transfer.  Restricting the
pool by provenance changes two things at once -- which database, and how many
candidates -- so the sensitivity analysis repeats each cell with the candidate
pool subsampled to a common size, and reports the achieved identity so that
cells differing only in how similar their best template was can be told from
cells differing in annotation route.

Cells with too little support are reported as such and no effect is estimated.

Usage:
    python scripts/analysis/provenance_transfer.py \
        --test TS0 --train TR0 \
        --out results/plot_data/provenance_transfer_TS0.tsv
"""
from __future__ import annotations

import argparse
import collections
import csv
import pathlib
import random
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from rba5 import datasets as ds  # noqa: E402
from rba5 import nnsearch, scoring, transfer  # noqa: E402

MIN_SUPPORT = 20  # fewer test RNAs than this in a cell: reported, not estimated


def source_db(rna_id: str) -> str:
    parts = rna_id.split("_")
    return parts[1] if rna_id.startswith("bpRNA_") and len(parts) > 2 else "OTHER"


def f1_of(pred, ref) -> float:
    f = scoring.score(pred, ref)["f1"]
    return 0.0 if f != f else f


def _one(job):
    qid, qseq, templates = job
    hits = nnsearch.search_one(qseq, templates, top_k=len(templates))
    return qid, [(h.template_id, h.identity, h.score, h.template_length) for h in hits]


def best(cands, allowed, qlen, cap=None, rng=None):
    """Nearest allowed template under the project's one tie-break rule."""
    pool = [c for c in cands if c[0] in allowed]
    if cap is not None and len(pool) > cap:
        pool = rng.sample(pool, cap)
    if not pool:
        return None
    return min(pool, key=lambda c: nnsearch.rank_key(c, qlen))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    test = ds.load(args.test)
    train = ds.load(args.train)
    ids = sorted(test)[: args.limit] if args.limit else sorted(test)

    train_by_db: dict[str, set[str]] = collections.defaultdict(set)
    for k in train:
        train_by_db[source_db(k)].add(k)
    dbs = sorted(train_by_db, key=lambda d: -len(train_by_db[d]))
    # Common cap for the size-controlled arm: the smallest database worth using.
    cap = min(len(v) for v in train_by_db.values() if len(v) >= 100)
    print(f"training databases: " + ", ".join(f"{d}={len(train_by_db[d])}" for d in dbs))
    print(f"size-controlled arm subsamples every pool to {cap} candidates", flush=True)

    templates = nnsearch.prepare_templates({k: v.seq for k, v in train.items()})
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        jobs = [(i, test[i].seq, templates) for i in ids]
        for n, (qid, cands) in enumerate(ex.map(_one, jobs, chunksize=1), 1):
            ref = set(map(tuple, test[qid].pairs))
            qdb = source_db(qid)
            for tdb in dbs:
                allowed = train_by_db[tdb]
                row = {
                    "rna_id": qid, "test_db": qdb, "train_db": tdb,
                    "n_candidates": len(allowed), "length": test[qid].length,
                    "n_ref_pairs": len(ref),
                }
                hit = best(cands, allowed, test[qid].length)
                if hit is None:
                    rows.append({**row, "identity": "", "f1": "", "n_pred": "",
                                 "identity_capped": "", "f1_capped": ""})
                    continue
                pred, _ = transfer.transfer_pairs(test[qid].seq, train[hit[0]])
                row.update(identity=round(hit[1], 6), f1=round(f1_of(pred, ref), 6),
                           n_pred=len(pred), template_id=hit[0])
                # Size-controlled repeat: same database, pool cut to `cap`.
                rng = random.Random(f"{qid}|{tdb}")
                hc = best(cands, allowed, test[qid].length, cap=cap, rng=rng)
                if hc is None:
                    row.update(identity_capped="", f1_capped="")
                else:
                    pc, _ = transfer.transfer_pairs(test[qid].seq, train[hc[0]])
                    row.update(identity_capped=round(hc[1], 6),
                               f1_capped=round(f1_of(pc, ref), 6))
                rows.append(row)
            if n % 100 == 0:
                print(f"  {n}/{len(ids)}", flush=True)

    outp = pathlib.Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    fields = ["rna_id", "test_db", "train_db", "n_candidates", "length", "n_ref_pairs",
              "template_id", "identity", "f1", "n_pred", "identity_capped", "f1_capped"]
    with outp.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
    print(f"wrote {outp} ({len(rows)} rows)")

    # Cell summary, with support stated and thin cells left unestimated.
    cells = collections.defaultdict(list)
    for r in rows:
        if r.get("f1") != "":
            cells[(r["test_db"], r["train_db"])].append((float(r["f1"]), float(r["identity"])))
    print(f"\n{'test_db':<10}{'train_db':<10}{'n':>6}{'mean F1':>10}{'mean id':>10}   note")
    for (td, rd), vals in sorted(cells.items()):
        n = len(vals)
        note = "" if n >= MIN_SUPPORT else f"support below {MIN_SUPPORT}: not estimated"
        f = sum(v[0] for v in vals) / n
        i = sum(v[1] for v in vals) / n
        print(f"{td:<10}{rd:<10}{n:>6}{f:>10.4f}{i:>10.4f}   {note}")


if __name__ == "__main__":
    main()
