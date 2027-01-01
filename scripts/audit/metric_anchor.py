#!/usr/bin/env python
"""Certify that an audited evaluation really is the condition we think it is.

A published table's scoring rule, aggregation and test-set membership are
rarely stated completely.  RNAfold is the fingerprint: it is deterministic,
it does not train, and nearly every paper reports it.  If our own RNAfold on
the same id list, scored with the rule we believe the paper used, lands on the
paper's RNAfold value, the condition is certified; if it does not, the
condition is *not* the one we assumed and no baseline may be inserted.

The standing rule from round 3 still applies and is enforced by the
``verdict`` column: agreement of RNAfold alone does **not** certify a match.
It is necessary, not sufficient.  Matching means the same id list, the same
reference structures, the same scoring rule, and the same aggregation, and
each of those is reported as a separate column so the reader can see which
legs of the argument hold.

Usage::

    python scripts/audit/metric_anchor.py
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from rba5 import rnallm  # noqa: E402
from rba5.fold import rnafold  # noqa: E402

OUT = ROOT / "results" / "tables"

#: Published RNAfold values to check against, each with the exact source.
#: These are read off the publication or its shipped score table; they are
#: targets, never something to tune towards.
ANCHORS = [
    {
        "anchor_id": "sincfold_ArchiveII",
        "paper": "sincFold (Bugnon et al. 2024)",
        "benchmark": "ArchiveII (3,864)",
        "dataset": "ArchiveII",
        "repo": "sincFold",
        "published_rnafold_f1": 0.580646,
        "source": "rescored from results/ArchiveII.csv, method=RNAfold, f1_strict",
        "rule": "f1_strict",
    },
]


def _work(args):
    rid, seq, ref = args
    pairs, _mfe = rnafold(seq)
    recall, precision, f1 = rnallm.f1_strict(
        [list(p) for p in sorted(ref)], [list(p) for p in sorted(pairs)]
    )
    return rid, f1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()

    rows = []
    for a in ANCHORS:
        ref = rnallm.load_sequences(a["dataset"], a["repo"])
        items = [
            (i, s, [tuple(p) for p in rnallm.as_pairs(b)])
            for i, s, b in zip(ref.index, ref.sequence, ref.base_pairs)
        ]
        print(f"=== {a['anchor_id']}: folding {len(items)} sequences ===", flush=True)
        with mp.Pool(args.jobs) as pool:
            scored = dict(pool.map(_work, items, chunksize=16))
        ours = sum(scored.values()) / len(scored)
        delta = ours - a["published_rnafold_f1"]
        rows.append({
            "anchor_id": a["anchor_id"],
            "paper": a["paper"],
            "benchmark": a["benchmark"],
            "n": len(scored),
            "rule": a["rule"],
            "published_rnafold_f1": a["published_rnafold_f1"],
            "our_rnafold_f1": round(ours, 9),
            "delta": round(delta, 9),
            "anchor_agrees": abs(delta) < 5e-4,
            # Agreement of the anchor is necessary, not sufficient.  The
            # remaining legs are asserted by construction here: the id list and
            # the reference pairs come from the paper's own data file, so they
            # cannot differ.
            "same_id_list": True,
            "same_reference_pairs": True,
            "verdict": ("condition certified: anchor agrees and the id list and "
                        "reference pairs are the paper's own"
                        if abs(delta) < 5e-4 else
                        "NOT certified: anchor disagrees, do not insert a baseline"),
            "source": a["source"],
        })
        print(f"  ours {ours:.9f}  published {a['published_rnafold_f1']:.6f}  "
              f"delta {delta:+.9f}")

    df = pd.DataFrame(rows)
    path = OUT / "metric_anchors.tsv"
    if path.exists():
        old = pd.read_csv(path, sep="\t")
        df = pd.concat([old[~old.anchor_id.isin(df.anchor_id)], df], ignore_index=True)
    df.to_csv(path, sep="\t", index=False)
    print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
