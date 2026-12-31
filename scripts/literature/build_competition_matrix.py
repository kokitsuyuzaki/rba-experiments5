#!/usr/bin/env python3
"""Build results/tables/competition_matrix.tsv from the screened competitor list.

The matrix is a claim about other people's work, so every cell is one of

  yes        the paper does this, with a quotation in docs/literature/competitors/
  partial    the paper does something adjacent; the cell note says what
  no         we read the relevant sections and it is absent
  unknown    we could not read enough of the paper to say

"no" is only written where the full text was read.  Where only an abstract or a
blocked page was available the cell is "unknown", and the paper is not counted
as lacking the feature.

Input: docs/literature/competitors.tsv (hand-filled, one row per competitor).
"""
from __future__ import annotations

import csv
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
SRC = REPO / "docs" / "literature" / "competitors.tsv"
OUT = REPO / "results" / "tables" / "competition_matrix.tsv"

AXES = [
    ("n_methods_compared", "number of prediction methods compared"),
    ("n_datasets", "number of evaluation datasets"),
    ("reconstructs_original_experiments", "reconstructs the original papers' own experiments"),
    ("audits_at_claim_level", "audits at the level of the original papers' claims"),
    ("family_wise_split", "family-wise split"),
    ("clan_wise_split", "clan-wise split"),
    ("structure_similarity_split", "split by structural similarity"),
    ("continuous_similarity_performance", "continuous similarity-performance relationship"),
    ("nn_structure_transfer_baseline", "nearest-neighbour structure-transfer baseline"),
    ("pretraining_corpus_audit", "audit of pretraining data"),
    ("pseudo_label_audit", "audit of pseudo-labels"),
    ("controlled_retraining", "retraining with a controlled training-set size"),
    ("random_removal_control", "random-removal control group"),
    ("pair_level_decomposition", "base-pair-level decomposition of predictive ability"),
]


def main() -> None:
    if not SRC.exists():
        raise SystemExit(f"{SRC} not found")
    rows = list(csv.DictReader(SRC.open(), delimiter="\t"))
    allowed = {"yes", "no", "partial", "unknown"}
    problems = []
    for r in rows:
        for axis, _label in AXES[2:]:
            v = (r.get(axis) or "").strip()
            if v not in allowed:
                problems.append(f"{r['short_name']}.{axis} = {v!r}")
    if problems:
        print("cells outside the allowed vocabulary:", file=sys.stderr)
        for p in problems:
            print("  " + p, file=sys.stderr)
        raise SystemExit(1)

    cols = ["short_name", "citation", "year", "venue", "doi", "fulltext_read"] + [a for a, _ in AXES] + ["notes"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    print(f"wrote {OUT} ({len(rows)} competitors)")
    for axis, label in AXES[2:]:
        counts = {}
        for r in rows:
            counts[r[axis]] = counts.get(r[axis], 0) + 1
        print(f"  {label}: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))


if __name__ == "__main__":
    main()
