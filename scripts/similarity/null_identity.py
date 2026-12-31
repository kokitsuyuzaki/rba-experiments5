#!/usr/bin/env python3
"""How much identity does the *best* of N unrelated sequences reach?

Global alignment identity between two unrelated RNAs is not 0: with a
four-letter alphabet and affine gaps, two random sequences of similar length
align at roughly half their columns, and taking the maximum over a training
set of 10,814 candidates pushes that number higher still.  Without this
calibration a "maximum identity of 0.52 to the training set" would read as
appreciable homology when it is in fact the floor.

The null is built by dinucleotide-shuffling every *training* sequence (Altschul
and Erickson's Euler-path shuffle, via ViennaRNA's ``ushuffle``-equivalent
implemented here directly), which preserves length and dinucleotide
composition, and then searching each real test RNA against that shuffled set.
Test sequences are left untouched, so what changes is only whether the
training set contains anything genuinely related.

Usage:
    python scripts/similarity/null_identity.py --test TS0 --train TR0 \
        --n-queries 200 --seed 1 --out results/tables/null_identity_TS0_TR0.tsv
"""
from __future__ import annotations

import argparse
import pathlib
import random
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from rba5 import datasets as ds  # noqa: E402
from rba5.nnsearch import prepare_templates, search_one  # noqa: E402


def dinucleotide_shuffle(seq: str, rng: random.Random) -> str:
    """Euler-path dinucleotide shuffle: preserves length and dinucleotide counts."""
    if len(seq) < 4:
        return seq
    # Build the multigraph of dinucleotide edges.
    edges: dict[str, list[str]] = {}
    for a, b in zip(seq, seq[1:]):
        edges.setdefault(a, []).append(b)
    last = seq[-1]
    # Choose, for every vertex but the last, a last-edge forming a tree to
    # `last`; retry until the choice is connected (Altschul-Erickson).
    for _attempt in range(200):
        last_edge: dict[str, str] = {}
        for v, outs in edges.items():
            if v != last:
                last_edge[v] = rng.choice(outs)
        # connectivity to `last` through the chosen last-edges
        ok = True
        for v in last_edge:
            seen, cur = set(), v
            while cur != last:
                if cur in seen or cur not in last_edge:
                    ok = False
                    break
                seen.add(cur)
                cur = last_edge[cur]
            if not ok:
                break
        if ok:
            break
    else:
        return "".join(rng.sample(seq, len(seq)))

    order: dict[str, list[str]] = {}
    for v, outs in edges.items():
        rest = list(outs)
        if v in last_edge:
            rest.remove(last_edge[v])
            rng.shuffle(rest)
            rest.append(last_edge[v])
        else:
            rng.shuffle(rest)
        order[v] = rest

    out = [seq[0]]
    cur = seq[0]
    idx: dict[str, int] = {v: 0 for v in order}
    for _ in range(len(seq) - 1):
        nxt = order[cur][idx[cur]]
        idx[cur] += 1
        out.append(nxt)
        cur = nxt
    return "".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--n-queries", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    test = ds.load(args.test)
    train = ds.load(args.train)

    qids = sorted(test)
    if args.n_queries < len(qids):
        qids = sorted(rng.sample(qids, args.n_queries))

    shuffled = {k: dinucleotide_shuffle(train[k].seq, rng) for k in sorted(train)}
    real_templates = prepare_templates({k: v.seq for k, v in train.items()})
    null_templates = prepare_templates(shuffled)

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as fh:
        fh.write("test_set\ttrain_set\trna_id\tlength\tidentity_real\tidentity_null\ttemplate_real\ttemplate_null\n")
        for n, qid in enumerate(qids, 1):
            q = test[qid]
            real = search_one(q.seq, real_templates, top_k=1)[0]
            null = search_one(q.seq, null_templates, top_k=1)[0]
            fh.write(f"{args.test}\t{args.train}\t{qid}\t{q.length}\t{real.identity:.6f}\t"
                     f"{null.identity:.6f}\t{real.template_id}\t{null.template_id}\n")
            if n % 25 == 0:
                print(f"  {n}/{len(qids)}", file=sys.stderr, flush=True)
    print(f"wrote {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
