#!/usr/bin/env python3
"""Same family, different annotation route: does the route itself matter?

The cross-database table (provenance_transfer.py) shows a strong diagonal --
transfer works better when template and test RNA come from the same database --
but that comparison is confounded twice over.  Each database in bpRNA covers
largely different RNA classes (CRW is ribosomal, RNP is RNase P, tmRNA is
tmRNA), so "same database" is mostly "same family"; and the databases differ
enormously in size, so the diagonal cell for Rfam has 9,594 candidates to
choose from while tmRNA has 145.

This script removes both confounds.  It uses only the Rfam families that bpRNA
populated from more than one database, and within such a family compares
transferring from a template of one database against a template of another.
Family, and so RNA class, is held fixed; only the route by which the template's
reference structure was produced varies.

Rfam-derived structures were made by projecting a family consensus onto each
member sequence through an alignment (Danaee et al. 2018), which is what
transfer does.  If that route is what flatters transfer, a template annotated
that way should help a test RNA annotated the same way more than an equally
similar template annotated from comparative analysis of its own.  The pool is
capped to a common size per family so that the comparison is not about how many
candidates each database offers, and the achieved identity is reported so that
a route effect can be told from a closeness effect.

Usage:
    python scripts/analysis/within_family_provenance.py \
        --test TS0 --train TR0 \
        --test-rfam results/tables/rfam/rfam_TS0.tsv \
        --train-rfam results/tables/rfam/rfam_TR0.tsv \
        --out results/plot_data/within_family_provenance_TS0.tsv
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

MIN_PER_CELL = 10


def source_db(rna_id: str) -> str:
    p = rna_id.split("_")
    return p[1] if rna_id.startswith("bpRNA_") and len(p) > 2 else "OTHER"


def read_rfam(path):
    return {r["rna_id"]: r["rfam_acc"] for r in csv.DictReader(open(path), delimiter="\t")}


def f1_of(pred, ref):
    f = scoring.score(pred, ref)["f1"]
    return 0.0 if f != f else f


def _one(job):
    qid, qseq, templates = job
    hits = nnsearch.search_one(qseq, templates, top_k=len(templates))
    return qid, [(h.template_id, h.identity, h.score, h.template_length) for h in hits]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--test-rfam", required=True)
    ap.add_argument("--train-rfam", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    test, train = ds.load(args.test), ds.load(args.train)
    test_fam, train_fam = read_rfam(args.test_rfam), read_rfam(args.train_rfam)

    # Families bpRNA populated from more than one database.
    by_fam: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    members: dict[tuple[str, str], list[str]] = collections.defaultdict(list)
    for k, f in train_fam.items():
        if f == "unknown":
            continue
        by_fam[f][source_db(k)] += 1
        members[(f, source_db(k))].append(k)
    multi = {f for f, c in by_fam.items() if len(c) > 1}

    ids = sorted(i for i in test if test_fam.get(i) in multi)
    print(f"{len(multi)} families span more than one database")
    print(f"{len(ids)} test RNAs fall in them", flush=True)
    if not ids:
        sys.exit("no test RNA in a multi-database family")

    templates = nnsearch.prepare_templates({k: v.seq for k, v in train.items()})
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        jobs = [(i, test[i].seq, templates) for i in ids]
        for n, (qid, cands) in enumerate(ex.map(_one, jobs, chunksize=1), 1):
            fam = test_fam[qid]
            ref = set(map(tuple, test[qid].pairs))
            present = [d for d in by_fam[fam] if members[(fam, d)]]
            # Common cap: the smallest same-family pool among the databases, so
            # each route is offered the same number of candidates.
            cap = min(len(members[(fam, d)]) for d in present)
            idmap = {c[0]: c for c in cands}
            for d in present:
                pool = [idmap[k] for k in sorted(members[(fam, d)]) if k in idmap]
                if not pool:
                    continue
                rng = random.Random(f"{qid}|{fam}|{d}")
                capped = rng.sample(pool, cap) if len(pool) > cap else pool
                best = min(capped, key=lambda c: nnsearch.rank_key(c, test[qid].length))
                pred, _ = transfer.transfer_pairs(test[qid].seq, train[best[0]])
                rows.append({
                    "rna_id": qid, "rfam_acc": fam, "test_db": source_db(qid),
                    "template_db": d, "same_route": source_db(qid) == d,
                    "n_in_family": len(pool), "cap": cap,
                    "template_id": best[0], "identity": round(best[1], 6),
                    "f1": round(f1_of(pred, ref), 6), "n_pred": len(pred),
                    "n_ref_pairs": len(ref), "length": test[qid].length,
                })
            if n % 50 == 0:
                print(f"  {n}/{len(ids)}", flush=True)

    outp = pathlib.Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    with outp.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {outp} ({len(rows)} rows)")

    cells = collections.defaultdict(list)
    for r in rows:
        cells[(r["rfam_acc"], r["test_db"], r["template_db"])].append((r["f1"], r["identity"]))
    print(f"\n{'family':<10}{'test db':<9}{'tmpl db':<9}{'n':>5}{'F1':>8}{'ident':>8}   note")
    for (f, td, pd_), v in sorted(cells.items()):
        note = "" if len(v) >= MIN_PER_CELL else f"n<{MIN_PER_CELL}: not estimated"
        print(f"{f:<10}{td:<9}{pd_:<9}{len(v):>5}"
              f"{sum(x[0] for x in v)/len(v):>8.3f}{sum(x[1] for x in v)/len(v):>8.3f}   {note}")


if __name__ == "__main__":
    main()
