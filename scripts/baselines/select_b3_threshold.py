#!/usr/bin/env python3
"""Choose baseline B3's switch-over identity on a validation set only.

B3 predicts by structure transfer when the best training neighbour is similar
enough and by RNAfold otherwise.  The cutoff is a free parameter, so it is
fitted here on the *validation* split of the audited paper (VL0 for the bpRNA-1m
benchmark) and then passed unchanged to the test sets.  Nothing about the test
RNAs, their neighbours or their reference structures enters this choice, and
the per-threshold validation curve is written out so the choice is auditable.

Usage:
    python scripts/baselines/select_b3_threshold.py --val VL0 --train TR0 \
        --neighbours results/tables/neighbours/VL0_vs_TR0.tsv.gz \
        --out results/tables/b3_threshold_VL0_TR0.tsv
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from run_baselines import read_neighbours  # noqa: E402

from rba5 import datasets as ds  # noqa: E402
from rba5.compat import aggregate_mxfold2, score_mxfold2  # noqa: E402
from rba5.fold import rnafold  # noqa: E402
from rba5.transfer import knn_transfer  # noqa: E402

_TRAIN = {}
_NEIGH = {}


def _init(train, neigh):
    global _TRAIN, _NEIGH
    _TRAIN, _NEIGH = train, neigh


def _one(rna):
    nbrs = _NEIGH.get(rna.rna_id, [])
    res = knn_transfer(rna, _TRAIN, k=1, complementarity_filter=True, neighbours=nbrs)
    fold_pairs, _ = rnafold(rna.seq)
    return (
        rna.rna_id,
        nbrs[0].identity if nbrs else float("nan"),
        score_mxfold2(res.pairs, rna.pairs, rna.length),
        score_mxfold2(fold_pairs, rna.pairs, rna.length),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--neighbours", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--processes", type=int, default=32)
    args = ap.parse_args()

    val = ds.load(args.val)
    train = ds.load(args.train)
    neigh = read_neighbours(args.neighbours, top_k=1)

    with mp.Pool(args.processes, initializer=_init, initargs=(train, neigh)) as pool:
        rows = pool.map(_one, [val[k] for k in sorted(val)], chunksize=8)

    grid = [round(0.30 + 0.01 * i, 2) for i in range(61)]  # 0.30 .. 0.90
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    best = None
    with out.open("w") as fh:
        fh.write("val_set\ttrain_set\tthreshold\tn\tn_transfer\tn_fold\tf_mean\tppv_mean\tsen_mean\n")
        for thr in grid:
            chosen = [(t if (ident == ident and ident >= thr) else f) for _i, ident, t, f in rows]
            n_transfer = sum(1 for _i, ident, _t, _f in rows if ident == ident and ident >= thr)
            agg = aggregate_mxfold2(chosen)
            fh.write(f"{args.val}\t{args.train}\t{thr}\t{agg['n']}\t{n_transfer}\t"
                     f"{agg['n'] - n_transfer}\t{agg['f']:.6f}\t{agg['ppv']:.6f}\t{agg['sen']:.6f}\n")
            if best is None or agg["f"] > best[1]:
                best = (thr, agg["f"])
        # reference points
        for label, idx in (("always_transfer", 2), ("always_fold", 3)):
            agg = aggregate_mxfold2([r[idx] for r in rows])
            fh.write(f"{args.val}\t{args.train}\t{label}\t{agg['n']}\t\t\t{agg['f']:.6f}\t"
                     f"{agg['ppv']:.6f}\t{agg['sen']:.6f}\n")
    print(f"best threshold {best[0]} with validation F {best[1]:.4f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
