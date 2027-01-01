#!/usr/bin/env python
"""Tier C audit of BPfold (Zhu et al.), promoting it from Tier D.

BPfold's release ``v0.2`` ships ``BPfold_test_results.tar.gz``: predicted
structures as bpseq, per sequence, for six test sets.  That turns what was a
published-aggregate audit into a rescoring audit, and it makes five non-TS0
benchmarks available at once.

======================  =====  ===================================================
test set                 n     note
======================  =====  ===================================================
bpRNA (TS0)             1305   the benchmark round 3 already used
archiveII               3966   a different ArchiveII build from sinc-lab's 3,864
bpRNAnew                5401
Rfam12.3-14.10         10791
Rfam14.10-15.0           436
PDB_test                 116   TS1+TS2+TS3, experimental structures
======================  =====  ===================================================

The training-set correction
---------------------------
``BPfold_data.tar.gz`` ships ``data_index.yaml``, whose ``train`` section
names every training file.  Counted there, BPfold trains on **12,114 bpRNA
structures plus 669 PDB structures**, 12,783 in all.  The 12,114 is TR0
(10,814) together with VL0 (1,300); confirmed by counting the shipped
directories.

Round 3 inserted B1f against TR0 alone.  That was the wrong template set for
this paper's claim, and it is corrected here rather than carried forward: a
1-NN baseline is only a fair comparison if it may draw on the same structures
the model was trained on.  The earlier verdict is recomputed, not inherited,
and the comparison moves in BPfold's favour or against it as the arithmetic
says.

Usage::

    python scripts/audit/bpfold_tier_c.py --list
    python scripts/audit/bpfold_tier_c.py
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from rba5 import rnallm  # noqa: E402

DATA = Path(os.environ.get("RBA5_DATA_ROOT", "/data/rba5")) / "raw" / "bpfold"
PRED_DIR = DATA / "extract_results" / "BPfold_test_results"
REF_DIR = DATA / "extract_data" / "BPfold_data"
OUT = ROOT / "results" / "tables" / "bpfold"

TESTSETS = {
    "bpRNA": {"pred": "bpRNA", "ref": "bpRNA/TS0", "n": 1305},
    "archiveII": {"pred": "archiveII", "ref": "archiveII/archiveII", "n": 3966},
    "bpRNAnew": {"pred": "bpRNAnew", "ref": "bpRNAnew/bpRNAnew.nr500.canonicals", "n": 5401},
    "Rfam12.3-14.10": {"pred": "Rfam12.3-14.10", "ref": "Rfam12.3-14.10", "n": 10791},
    "PDB_test": {"pred": "PDB_test", "ref": "PDB_test", "n": 116},
}


def read_bpseq(path: Path) -> tuple[str, list[list[int]]]:
    """``(sequence, 1-indexed pairs)`` from a bpseq file.

    Each pair appears twice in bpseq, once from each partner; only ``i < j``
    is kept so the list matches the reference convention.
    """
    seq: list[str] = []
    pairs: list[list[int]] = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            try:
                i, base, j = int(parts[0]), parts[1], int(parts[2])
            except ValueError:
                continue
            seq.append(base)
            if j > i:
                pairs.append([i, j])
    return "".join(seq).upper().replace("T", "U"), sorted(pairs)


def collect(directory: Path) -> dict[str, tuple[str, list[list[int]]]]:
    out = {}
    for p in sorted(directory.rglob("*.bpseq")):
        out[p.stem] = read_bpseq(p)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="just show what is present")
    ap.add_argument("--testsets", nargs="*", default=list(TESTSETS))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    if args.list:
        for name, cfg in TESTSETS.items():
            pd_ = PRED_DIR / cfg["pred"]
            rd = REF_DIR / cfg["ref"]
            print(f"{name:>16}  preds {len(list(pd_.rglob('*.bpseq'))) if pd_.exists() else 'MISSING':>6}"
                  f"  refs {len(list(rd.rglob('*.bpseq'))) if rd.exists() else 'MISSING':>6}"
                  f"  expected {cfg['n']}")
        return 0

    rows, per_seq_rows = [], []
    for name in args.testsets:
        cfg = TESTSETS[name]
        pdir, rdir = PRED_DIR / cfg["pred"], REF_DIR / cfg["ref"]
        if not pdir.exists() or not rdir.exists():
            print(f"skip {name}: missing {pdir if not pdir.exists() else rdir}")
            continue
        preds, refs = collect(pdir), collect(rdir)
        common = sorted(set(preds) & set(refs))
        print(f"\n=== {name}: {len(preds)} preds, {len(refs)} refs, {len(common)} matched "
              f"(expected {cfg['n']}) ===")
        if not common:
            continue

        seq_mismatch = 0
        f1s = []
        for rid in common:
            pseq, ppairs = preds[rid]
            rseq, rpairs = refs[rid]
            if pseq != rseq:
                seq_mismatch += 1
                continue
            recall, precision, f1 = rnallm.f1_strict(rpairs, ppairs)
            f1s.append(f1)
            per_seq_rows.append({"testset": name, "rna_id": rid, "method": "BPfold",
                                 "f1": round(f1, 9), "length": len(rseq),
                                 "n_ref_pairs": len(rpairs)})
        if seq_mismatch:
            print(f"  {seq_mismatch} sequence mismatches between prediction and "
                  f"reference, excluded rather than scored")
        s = pd.Series(f1s)
        print(f"  BPfold mean F1 {s.mean():.9f}  median {s.median():.9f}  n={len(s)}")
        rows.append({"testset": name, "method": "BPfold", "n": len(s),
                     "mean_f1": round(s.mean(), 9), "median_f1": round(s.median(), 9),
                     "n_sequence_mismatch": seq_mismatch,
                     "n_pred_files": len(preds), "n_ref_files": len(refs)})

    pd.DataFrame(per_seq_rows).to_csv(OUT / "per_sequence_bpfold.tsv", sep="\t", index=False)
    pd.DataFrame(rows).to_csv(OUT / "bpfold_rescored.tsv", sep="\t", index=False)
    print(f"\nwrote {OUT / 'bpfold_rescored.tsv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
