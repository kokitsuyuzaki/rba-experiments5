#!/usr/bin/env python
"""1-NN structure transfer against BPfold's own training set.

BPfold's ``data_index.yaml`` lists its training files: 12,114 bpRNA
structures (TR0's 10,814 together with VL0's 1,300) and 669 PDB structures,
12,783 in all.  Round 3 inserted B1f against TR0 alone, which is not the
template set this paper's claim deserves: a retrieval baseline is only a fair
comparison when it may draw on the same structures the model trained on.

So every BPfold test set is rescored here against the full 12,783, and the
earlier verdicts are recomputed rather than carried forward.

Usage::

    python scripts/audit/bpfold_baselines.py --testsets PDB_test --jobs 8
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from rba5 import nn_baseline as nb  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts" / "audit"))
from bpfold_tier_c import REF_DIR, TESTSETS, collect  # noqa: E402

OUT = ROOT / "results" / "predictions" / "bpfold"

#: The training set, as ``data_index.yaml`` defines it.
TRAIN_DIRS = [
    ("bpRNA_TR0", REF_DIR / "bpRNA" / "TR0", 10814),
    ("bpRNA_VL0", REF_DIR / "bpRNA" / "VL0", 1300),
    ("PDB_669", REF_DIR / "PDB_669", 669),
]


def load_training() -> tuple[dict[str, str], dict[str, list]]:
    seqs: dict[str, str] = {}
    pairs: dict[str, list] = {}
    for name, directory, expected in TRAIN_DIRS:
        got = collect(directory)
        print(f"  {name}: {len(got)} structures (expected {expected})"
              + ("" if len(got) == expected else "  <-- COUNT DISAGREES"))
        for rid, (seq, bp) in got.items():
            if rid in seqs:
                continue
            seqs[rid] = seq
            pairs[rid] = bp
    print(f"  training set total: {len(seqs)} (expected 12783)")
    return seqs, pairs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--testsets", nargs="*", default=list(TESTSETS))
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 4) // 4))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    print("=== BPfold training set ===")
    tseqs, tpairs_raw = load_training()
    templates, tpairs, exact = nb.build_templates(tseqs, tpairs_raw)

    for name in args.testsets:
        path = OUT / f"{name}.tsv.gz"
        if path.exists() and not args.force:
            print(f"{name}: already done, skipping")
            continue
        cfg = TESTSETS[name]
        rdir = REF_DIR / cfg["ref"]
        if not rdir.exists():
            print(f"{name}: missing references at {rdir}")
            continue
        refs = collect(rdir)
        items = [
            (rid, seq, bp, f"bpfold_{name}", "")
            for rid, (seq, bp) in sorted(refs.items())
        ]
        print(f"\n=== bpfold_{name}: {len(items)} queries x {len(templates)} templates ===",
              flush=True)
        rows = nb.run(items, templates, tpairs, exact, jobs=args.jobs, label=name)
        tmp = path.with_suffix(".tmp.gz")
        pd.DataFrame(rows, columns=nb.COLUMNS).sort_values(["method", "rna_id"]).to_csv(
            tmp, sep="\t", index=False, compression="gzip")
        tmp.replace(path)
        d = pd.DataFrame(rows)
        for m in ("B1f", "B_exact"):
            g = d[(d.method == m) & (d.abstained == 0)]
            ab = int((d[d.method == m].abstained == 1).sum())
            print(f"  {m}: n={len(g)} abstained={ab} "
                  + (f"mean F1={g.f1.astype(float).mean():.6f}" if len(g) else ""))
        print(f"  wrote {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
