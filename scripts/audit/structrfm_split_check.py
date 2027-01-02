#!/usr/bin/env python
"""Is structRFM's secondary-structure split the TS0 this audit already holds?

Round 5 §4.  structRFM ships its task data with the checkpoints (Zenodo
16754363), and its ``ssp`` task names a TR0 and a TS0.  Two benchmarks with
the same name are not the same benchmark, so this compares the identifiers
rather than the counts: 1,305 and 10,814 would match by coincidence in a
field where everyone starts from the same bpRNA release.

If the sets are identical then the condition is already rebuilt --- the
baseline computed for the other TS0 papers applies unchanged --- and what
remains for a full audit is the model's own predictions.  That is stated as
what it is: the split is verified, the comparison is not yet made.

Usage::

    python scripts/audit/structrfm_split_check.py
"""
from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = (Path(os.environ.get("RBA5_DATA_ROOT", "/data/rba5")) / "raw"
        / "structrfm" / "extract" / "tasks_data" / "seqcls_ssp" / "data" / "ssp")
OUT = ROOT / "results" / "tables" / "structrfm"


def their_ids(name: str) -> set[str]:
    path = DATA / f"{name}.lst"
    return {line.strip().split("/")[-1].replace(".bpseq", "")
            for line in path.read_text().split() if line.strip()}


def our_ids(path: str, column: str = "rna_id") -> set[str]:
    with (ROOT / path).open() as fh:
        return {r[column] for r in csv.DictReader(fh, delimiter="\t")}


def main() -> int:
    if not DATA.exists():
        print(f"structRFM task data not at {DATA}")
        return 1
    OUT.mkdir(parents=True, exist_ok=True)

    ts0_theirs, tr0_theirs = their_ids("TS0"), their_ids("TR0")
    ts0_ours = our_ids("results/tables/clusters_TS0.tsv")

    rows = [{
        "split": "TS0",
        "n_theirs": len(ts0_theirs), "n_ours": len(ts0_ours),
        "n_shared": len(ts0_theirs & ts0_ours),
        "only_theirs": len(ts0_theirs - ts0_ours),
        "only_ours": len(ts0_ours - ts0_theirs),
        "identical": ts0_theirs == ts0_ours,
    }, {
        "split": "TR0",
        "n_theirs": len(tr0_theirs), "n_ours": "",
        "n_shared": "", "only_theirs": "", "only_ours": "",
        "identical": "",
    }, {
        "split": "TR0 n TS0",
        "n_theirs": len(tr0_theirs & ts0_theirs), "n_ours": "",
        "n_shared": "", "only_theirs": "", "only_ours": "",
        "identical": "",
    }]

    with (OUT / "split_check.tsv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)

    print(f"TS0: theirs {len(ts0_theirs)}, ours {len(ts0_ours)}, "
          f"identical {ts0_theirs == ts0_ours}")
    print(f"TR0: {len(tr0_theirs)} ids, intersection with TS0 "
          f"{len(tr0_theirs & ts0_theirs)}")
    if ts0_theirs == ts0_ours:
        print("structRFM's ssp condition is the TS0 condition already audited; "
              "the baseline carries over and only the model's own predictions "
              "are outstanding.")
    print(f"wrote {(OUT / 'split_check.tsv').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
