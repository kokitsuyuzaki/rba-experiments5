#!/usr/bin/env python3
"""Fit baseline B3's switch-over identity inside a training set.

Several audited benchmarks (the Rivas TrainSetA/TestSetA split, the
RNAStrAlign-to-ArchiveII split) ship no validation set.  Fitting B3's cutoff on
the test set would be exactly the sin this project is auditing, so the cutoff
is fitted inside the training set instead: the training set is split
deterministically into a 80% template part and a 20% held-out part, the
held-out RNAs are searched against the template part only, and the cutoff that
maximises F there is carried unchanged to the test set.

The split is by hash of the sequence id, so it does not depend on file order,
and it is reported with the chosen value.

Usage:
    python scripts/baselines/internal_b3_threshold.py --train TrainSetA \
        --out results/tables/b3_threshold_TrainSetA_internal.tsv
"""
from __future__ import annotations

import argparse
import hashlib
import multiprocessing as mp
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from rba5 import datasets as ds  # noqa: E402
from rba5.compat import aggregate_mxfold2, score_mxfold2  # noqa: E402
from rba5.fold import rnafold  # noqa: E402
from rba5.nnsearch import mask_query, prepare_templates, search_one  # noqa: E402
from rba5.transfer import knn_transfer  # noqa: E402

_TEMPLATES: list[tuple[str, str]] = []
_POOL: dict = {}


def _init(templates, pool):
    global _TEMPLATES, _POOL
    _TEMPLATES, _POOL = templates, pool


def _one(item):
    rid, rna = item
    hits = search_one(mask_query(rna.seq), _TEMPLATES, top_k=1, query_masked=True)
    res = knn_transfer(rna, _POOL, k=1, complementarity_filter=True, neighbours=hits)
    fold_pairs, _ = rnafold(rna.seq)
    return (rid, hits[0].identity if hits else float("nan"),
            score_mxfold2(res.pairs, rna.pairs, rna.length),
            score_mxfold2(fold_pairs, rna.pairs, rna.length))


def holdout_split(ids: list[str], fraction: float = 0.2) -> tuple[list[str], list[str]]:
    """Deterministic split by id hash; independent of file order."""
    held, templ = [], []
    cut = int(fraction * (1 << 32))
    for i in ids:
        h = int(hashlib.sha256(i.encode()).hexdigest()[:8], 16)
        (held if h < cut else templ).append(i)
    return sorted(templ), sorted(held)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fraction", type=float, default=0.2)
    ap.add_argument("--processes", type=int, default=16)
    args = ap.parse_args()

    train = ds.load(args.train)
    templ_ids, held_ids = holdout_split(sorted(train), args.fraction)
    pool = {k: train[k] for k in templ_ids}
    templates = prepare_templates({k: v.seq for k, v in pool.items()})
    print(f"{args.train}: {len(templ_ids)} templates, {len(held_ids)} held out", file=sys.stderr)

    with mp.Pool(args.processes, initializer=_init, initargs=(templates, pool)) as p:
        rows = p.map(_one, [(k, train[k]) for k in held_ids], chunksize=4)

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    best = None
    with out.open("w") as fh:
        fh.write("train_set\tsplit\tthreshold\tn\tn_transfer\tf_mean\tppv_mean\tsen_mean\n")
        for i in range(61):
            thr = round(0.30 + 0.01 * i, 2)
            chosen = [(t if (ident == ident and ident >= thr) else f) for _i, ident, t, f in rows]
            n_t = sum(1 for _i, ident, _t, _f in rows if ident == ident and ident >= thr)
            agg = aggregate_mxfold2(chosen)
            fh.write(f"{args.train}\tinternal_holdout\t{thr}\t{agg['n']}\t{n_t}\t"
                     f"{agg['f']:.6f}\t{agg['ppv']:.6f}\t{agg['sen']:.6f}\n")
            if best is None or agg["f"] > best[1]:
                best = (thr, agg["f"])
        for label, idx in (("always_transfer", 2), ("always_fold", 3)):
            agg = aggregate_mxfold2([r[idx] for r in rows])
            fh.write(f"{args.train}\tinternal_holdout\t{label}\t{agg['n']}\t\t{agg['f']:.6f}\t"
                     f"{agg['ppv']:.6f}\t{agg['sen']:.6f}\n")
    print(f"best threshold {best[0]} with held-out F {best[1]:.4f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
