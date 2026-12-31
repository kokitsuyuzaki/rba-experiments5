#!/usr/bin/env python3
"""Single-linkage sequence-identity clusters within a test set.

Used as the resampling unit for every confidence interval: test RNAs that are
near-duplicates of one another carry roughly one sequence's worth of evidence,
not two.  Clustering is on the test set alone and uses no structure, so it does
not depend on anything the methods are being judged on.

Rfam families would be the natural unit; they are not distributed with these
benchmarks, so identity clusters stand in and the Rfam-based variant is run
separately where family labels are available.

Usage:
    python scripts/similarity/cluster_test_set.py --dataset TS0 --threshold 0.8 \
        --out results/tables/clusters_TS0.tsv
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from rba5 import datasets as ds  # noqa: E402
from rba5.nnsearch import mask_query, prepare_templates, search_one  # noqa: E402

_TEMPLATES: list[tuple[str, str]] = []
_THRESHOLD = 0.8
_TOP = 50


def _init(templates, threshold, top):
    global _TEMPLATES, _THRESHOLD, _TOP
    _TEMPLATES, _THRESHOLD, _TOP = templates, threshold, top


def _edges(item):
    qid, qseq = item
    hits = search_one(qseq, _TEMPLATES, top_k=_TOP, query_masked=True)
    return [(qid, h.template_id) for h in hits
            if h.template_id != qid and h.identity >= _THRESHOLD]


class DisjointSet:
    def __init__(self, items):
        self.parent = {i: i for i in items}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            # deterministic: the lexicographically smaller id becomes the root
            if rb < ra:
                ra, rb = rb, ra
            self.parent[rb] = ra


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--threshold", type=float, default=0.8)
    ap.add_argument("--top", type=int, default=50)
    ap.add_argument("--out", required=True)
    ap.add_argument("--processes", type=int, default=32)
    args = ap.parse_args()

    data = ds.load(args.dataset)
    templates = prepare_templates({k: v.seq for k, v in data.items()})
    queries = [(k, mask_query(data[k].seq)) for k in sorted(data)]

    with mp.Pool(args.processes, initializer=_init,
                 initargs=(templates, args.threshold, args.top)) as pool:
        all_edges = [e for batch in pool.imap(_edges, queries, chunksize=4) for e in batch]

    dsu = DisjointSet(sorted(data))
    for a, b in all_edges:
        dsu.union(a, b)

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sizes: dict[str, int] = {}
    for i in sorted(data):
        sizes[dsu.find(i)] = sizes.get(dsu.find(i), 0) + 1
    with out.open("w") as fh:
        fh.write("dataset\trna_id\tcluster_id\tcluster_size\tsource_prefix\tthreshold\n")
        for i in sorted(data):
            root = dsu.find(i)
            prefix = i.split("_")[1] if i.startswith("bpRNA_") and "_" in i[6:] else "NA"
            fh.write(f"{args.dataset}\t{i}\t{root}\t{sizes[root]}\t{prefix}\t{args.threshold}\n")
    n_cl = len(sizes)
    print(f"{args.dataset}: {len(data)} sequences -> {n_cl} clusters at identity >= {args.threshold} "
          f"(largest {max(sizes.values())}, singletons {sum(1 for v in sizes.values() if v == 1)})")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
