#!/usr/bin/env python
"""The 46 PDB test RNAs that are verbatim in BPfold's own training set.

Round 5 §2-3 asks for these to be checked one by one --- PDB accession,
chain, sequence, structure annotation, and which checkpoint the training
copy came from --- and for a correspondence table to come out.

Three of those five can be established from what is distributed, and two
cannot, which is itself the finding.

The test side carries its accession in its identifier (``1A9L-2D``), so the
entry is identifiable.  The training side does not: ``BPfold_data/PDB_669``
ships 669 files named ``PDB_1.bpseq`` to ``PDB_669.bpseq``, each holding an
index, a base and a partner and nothing else.  The accession and the chain
were removed when the set was packaged.  So for the training copy this
script reports what can be recovered --- the sequence, the structure, and
any accession whose published sequence matches exactly --- and records the
rest as not recoverable from the distribution rather than guessing it.

Neither can the checkpoint be attributed: BPfold releases its weights
without a manifest of which RNAs trained them, and the only statement
available is the one the paper makes about its training set as a whole.

What the table does settle is the part that matters for the audit: whether
the two copies carry the same structure, and therefore whether a lookup
that finds the training copy is given the test answer.

Usage::

    python scripts/audit/bpfold_pdb_correspondence.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from rba5 import rnallm, scoring  # noqa: E402

DATA = (Path(os.environ.get("RBA5_DATA_ROOT", "/data/rba5")) / "raw" / "bpfold"
        / "extract_data" / "BPfold_data")
TRAIN = DATA / "PDB_669" / "PDB"
PRED = ROOT / "results" / "predictions" / "bpfold" / "PDB_test.tsv.gz"
OUT = ROOT / "results" / "tables" / "bpfold"


def read_bpseq(path: Path) -> tuple[str, set[tuple[int, int]]]:
    seq, pairs = [], set()
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        i, base, partner = int(parts[0]), parts[1], int(parts[2])
        seq.append(base.upper().replace("T", "U"))
        if partner:
            pairs.add((min(i, partner), max(i, partner)))
    return "".join(seq), pairs


def load_test() -> dict[str, tuple[str, set]]:
    """The test references, which sit under TS1/TS2/TS3 rather than flat.

    ``test_data_fa/PDB_test`` holds sequences only; the structures are in
    ``PDB_test/TS{1,2,3}``, and the subset an RNA belongs to is recorded so
    it can be reported.
    """
    out = {}
    for p in sorted((DATA / "PDB_test").rglob("*.bpseq")):
        seq, pairs = read_bpseq(p)
        out[p.stem] = (seq, pairs, p.parent.name)
    return out


def main() -> int:
    if not TRAIN.exists():
        print(f"BPfold training data not at {TRAIN}")
        return 1
    OUT.mkdir(parents=True, exist_ok=True)

    pred = pd.read_csv(PRED, sep="\t")
    hits = pred[(pred.method == "B_exact") & (pred.abstained == 0)]

    test = load_test()
    train = {p.stem: read_bpseq(p) for p in sorted(TRAIN.glob("*.bpseq"))}

    # An independent PDB-derived collection, used only to see whether a
    # training sequence can be tied back to an accession.  A match is a
    # candidate, not a provenance claim: distinct entries share sequences.
    try:
        pdbrna = rnallm.load_sequences("PDB-RNA")
        by_seq: dict[str, list[str]] = {}
        for rid, s in zip(pdbrna.index, pdbrna.sequence):
            by_seq.setdefault(str(s).upper().replace("T", "U"), []).append(rid)
    except Exception:
        by_seq = {}

    rows = []
    for r in hits.itertuples():
        tid = r.nn_template
        tseq, tpairs = train.get(tid, ("", set()))
        qseq, qpairs, subset = test.get(r.rna_id, ("", set(), ""))
        same = qpairs == tpairs
        f1 = scoring.score(tpairs, qpairs)["f1"] if qpairs else float("nan")
        candidates = by_seq.get(tseq, [])
        rows.append({
            "test_id": r.rna_id,
            "test_pdb_accession": r.rna_id.split("-")[0],
            "test_subset": subset,
            "test_chain": "not in the distributed identifier",
            "train_id": tid,
            "train_pdb_accession": ("not recoverable: PDB_669 is distributed "
                                    "with identifiers stripped"),
            "train_accession_candidates_by_sequence":
                ";".join(candidates) if candidates else "",
            "length": len(qseq),
            "sequences_identical": qseq == tseq,
            "n_pairs_test": len(qpairs),
            "n_pairs_train": len(tpairs),
            "structures_identical": same,
            "f1_between_annotations": round(f1, 9) if f1 == f1 else "",
            "checkpoint_attribution": ("not possible: no per-RNA manifest is "
                                       "released with the weights"),
            "sequence": qseq,
        })

    d = pd.DataFrame(rows).sort_values("test_id")
    path = OUT / "pdb_exact_match_correspondence.tsv"
    d.to_csv(path, sep="\t", index=False)

    print(f"{len(d)} exact matches between BPfold's PDB test set and its "
          f"PDB_669 training set")
    print(f"  sequences identical (by construction): "
          f"{int(d.sequences_identical.sum())} of {len(d)}")
    print(f"  structures identical as well: "
          f"{int(d.structures_identical.sum())} of {len(d)}")
    diff = d[~d.structures_identical]
    if len(diff):
        vals = pd.to_numeric(diff.f1_between_annotations, errors="coerce")
        print(f"  where they differ, the two annotations agree to "
              f"F1 {vals.mean():.4f} on average (min {vals.min():.4f})")
    got = d.train_accession_candidates_by_sequence.astype(bool).sum()
    print(f"  training accession recoverable by exact sequence match "
          f"against PDB-RNA: {int(got)} of {len(d)}")
    print(f"  chain: not present in any distributed identifier")
    print(f"  checkpoint: no per-RNA manifest is released")
    print(f"wrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
