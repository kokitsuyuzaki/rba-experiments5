#!/usr/bin/env python3
"""Exhaustive train-test nearest-neighbour table (Phase 4, L1-L3).

For every RNA in a query dataset, align against every RNA in a target dataset
and record the top-k most similar templates with their global identity.  The
search is exhaustive: no prefilter, no heuristic, so the "maximum sequence
identity to the training set" column is exact by construction and nothing has
to be certified afterwards.

Usage:
    python scripts/similarity/compute_neighbours.py TS0 TR0 \
        --out results/tables/neighbours_TS0_vs_TR0.tsv.gz --top-k 20
"""
from __future__ import annotations

import argparse
import gzip
import multiprocessing as mp
import os
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from rba5 import datasets as ds  # noqa: E402
from rba5.nnsearch import Hit, mask_query, prepare_templates, search_one  # noqa: E402

_TEMPLATES: list[tuple[str, str]] = []
_TOP_K = 20


def _init(templates: list[tuple[str, str]], top_k: int) -> None:
    global _TEMPLATES, _TOP_K
    _TEMPLATES = templates
    _TOP_K = top_k


def _work(item: tuple[str, str]) -> tuple[str, list[Hit]]:
    qid, qseq = item
    return qid, search_one(qseq, _TEMPLATES, top_k=_TOP_K, query_masked=True)


COLUMNS = [
    "query_id", "query_dataset", "target_dataset", "rank", "template_id",
    "identity", "identity_semiglobal", "coverage", "score", "n_match",
    "aln_columns", "query_length", "template_length",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("target")
    ap.add_argument("--out", required=True)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--processes", type=int, default=min(32, os.cpu_count() or 8))
    ap.add_argument("--exclude-self", action="store_true",
                    help="drop template==query by id (for within-dataset searches)")
    args = ap.parse_args()

    q = ds.load(args.query)
    t = ds.load(args.target)
    templates = prepare_templates({k: v.seq for k, v in t.items()})
    queries = [(k, mask_query(q[k].seq)) for k in sorted(q)]
    print(f"{len(queries)} queries x {len(templates)} templates "
          f"= {len(queries) * len(templates) / 1e6:.1f}M alignments", file=sys.stderr)

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if out_path.suffix == ".gz" else open
    t0 = time.time()
    done = 0
    with opener(out_path, "wt") as fh:
        fh.write("\t".join(COLUMNS) + "\n")
        with mp.Pool(args.processes, initializer=_init,
                     initargs=(templates, args.top_k + (1 if args.exclude_self else 0))) as pool:
            for qid, hits in pool.imap(_work, queries, chunksize=4):
                qlen = q[qid].length
                rank = 0
                for h in hits:
                    if args.exclude_self and h.template_id == qid:
                        continue
                    rank += 1
                    if rank > args.top_k:
                        break
                    fh.write("\t".join(str(x) for x in [
                        qid, args.query, args.target, rank, h.template_id,
                        f"{h.identity:.6f}", f"{h.identity_semiglobal:.6f}", f"{h.coverage:.6f}",
                        h.score, h.n_match, h.aln_columns, qlen, h.template_length,
                    ]) + "\n")
                done += 1
                if done % 200 == 0:
                    el = time.time() - t0
                    print(f"  {done}/{len(queries)} ({el:.0f}s, eta {el / done * (len(queries) - done):.0f}s)",
                          file=sys.stderr, flush=True)
    print(f"wrote {out_path} in {time.time() - t0:.0f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
