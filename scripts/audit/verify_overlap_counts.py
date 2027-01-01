#!/usr/bin/env python
"""Independently recount the train-test overlap, without the ladder's code.

This produces no new numbers.  It recomputes the counts in
``results/tables/exact_overlap_by_setting.tsv`` from the raw data by a
deliberately different route and fails if they disagree.

Why a second route rather than a unit test: the overlap counts are the
headline of round 4, and the failure mode that matters is not a crash but a
plausible wrong number --- a split read with the wrong rule, a partition name
trusted over the run script, a join that silently dropped rows.  A test of
the ladder's own functions would reproduce any such mistake faithfully.  So
this script:

* reads the split tables itself and applies the training rule from the run
  scripts, rather than calling :func:`rba5.rnallm.split_ids`;
* compares sequences with a plain dictionary built here, rather than calling
  the ladder's set logic;
* does not import ``leakage_ladder`` at all.

It also re-derives, from the per-sequence prediction files, that the
dictionary baseline abstained exactly where no identical training sequence
exists --- the two were computed by different scripts and must agree.

Usage::

    python scripts/audit/verify_overlap_counts.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("RBA5_DATA_ROOT", "/data/rba5"))
REPO = DATA / "vendor" / "rna-llm-folding"
PRED = ROOT / "results" / "predictions" / "rnallm"
TAB = ROOT / "results" / "tables"

failures: list[str] = []


def check(ok: bool, message: str) -> None:
    print(("  ok    " if ok else "  FAIL  ") + message)
    if not ok:
        failures.append(message)


def own_split(setting: str):
    """Test and training ids, derived here from the run scripts' rules.

    Deliberately not :func:`rba5.rnallm.split_ids`: if that function has the
    rule wrong, calling it would hide the error rather than find it.
    """
    if setting == "ArchiveII_kfold":
        sp = pd.read_csv(REPO / "data" / "ArchiveII_kfold_splits.csv")
        for k in sorted(sp.fold.unique()):
            g = sp[sp.fold == k]
            # run_archiveii_kfold.py: train = partition != "test".
            yield k, g[g.partition == "test"].id.tolist(), g[g.partition != "test"].id.tolist()
    elif setting == "ArchiveII_famfold":
        sp = pd.read_csv(REPO / "data" / "ArchiveII_famfold_splits.csv")
        for k in sp.fold.unique():
            g = sp[sp.fold == k]
            yield k, g[g.partition == "test"].id.tolist(), g[g.partition != "test"].id.tolist()
    elif setting == "bpRNA_TS0":
        sp = pd.read_csv(REPO / "data" / "bpRNA_splits.csv")
        # run_bprna.py: train = TR0 concatenated with VL0.
        yield None, sp[sp.partition == "TS0"].id.tolist(), \
            sp[sp.partition.isin(["TR0", "VL0"])].id.tolist()
    elif setting == "bpRNA_new":
        sp = pd.read_csv(REPO / "data" / "bpRNA_splits.csv")
        yield None, sp[sp.partition == "new"].id.tolist(), \
            sp[sp.partition.isin(["TR0", "VL0"])].id.tolist()
    elif setting == "PDB-RNA":
        sp = pd.read_csv(REPO / "data" / "PDB-RNA_splits.csv")
        yield None, sp[sp.partition == "test"].id.tolist(), \
            sp[sp.partition == "train"].id.tolist()


DATASET = {"ArchiveII_kfold": "ArchiveII", "ArchiveII_famfold": "ArchiveII",
           "bpRNA_TS0": "bpRNA", "bpRNA_new": "bpRNA", "PDB-RNA": "PDB-RNA"}


def main() -> int:
    published = pd.read_csv(TAB / "exact_overlap_by_setting.tsv", sep="\t").set_index("setting")

    print("=== recounting overlap from the raw splits ===")
    for setting, dataset in DATASET.items():
        ref = pd.read_csv(REPO / "data" / f"{dataset}.csv").set_index("id")
        seq = ref.sequence.to_dict()
        bps = ref.base_pairs.to_dict()

        ov1 = ov2 = ov3 = n_test = 0
        abstain_expected: dict[str, bool] = {}
        for _fold, test_ids, train_ids in own_split(setting):
            # Map each training sequence to *every* structure it is annotated
            # with, not just the first.  A sequence can occur several times in
            # one training set under different annotations, and OV2 asks
            # whether *any* of them matches the test RNA's reference; keeping
            # one arbitrary representative undercounts it.
            train_seq: dict[str, set[str]] = {}
            for i in train_ids:
                train_seq.setdefault(seq[i], set()).add(bps[i])
            for i in test_ids:
                n_test += 1
                s = seq[i]
                present = s in train_seq
                abstain_expected[i] = not present
                if present:
                    ov1 += 1
                    if bps[i] in train_seq[s]:
                        ov2 += 1
                    else:
                        ov3 += 1

        if setting not in published.index:
            check(False, f"{setting}: not present in the published table")
            continue
        p = published.loc[setting]
        check(int(p.n_test) == n_test, f"{setting}: n_test {n_test} (table {int(p.n_test)})")
        check(int(p.OV1) == ov1, f"{setting}: OV1 {ov1} (table {int(p.OV1)})")
        check(int(p.OV2) == ov2, f"{setting}: OV2 {ov2} (table {int(p.OV2)})")
        check(int(p.OV3) == ov3, f"{setting}: OV3 {ov3} (table {int(p.OV3)})")

        # The dictionary baseline was written by a different script; its
        # abstentions must fall exactly where no identical sequence exists.
        files = sorted(PRED.glob(f"{setting}*.tsv.gz"))
        if files:
            d = pd.concat([pd.read_csv(f, sep="\t") for f in files], ignore_index=True)
            d = d[d.method == "B_exact"]
            got = dict(zip(d.rna_id, d.abstained == 1))
            shared = set(got) & set(abstain_expected)
            bad = [i for i in shared if got[i] != abstain_expected[i]]
            check(not bad, f"{setting}: B_exact abstains exactly where it should "
                           f"({len(shared)} RNAs checked, {len(bad)} disagree)")

    print("\n=== the four headline ArchiveII numbers ===")
    ref = pd.read_csv(REPO / "data" / "ArchiveII.csv")
    check(len(ref) == 3864, f"ArchiveII holds {len(ref)} RNAs")
    check(ref.sequence.nunique() == 3353,
          f"of which {ref.sequence.nunique()} sequences are distinct")
    k = published.loc["ArchiveII_kfold"]
    check(int(k.OV1) == 692 and int(k.OV2) == 664,
          f"random 5-fold: {int(k.OV1)} identical sequences, {int(k.OV2)} with the structure")
    f = published.loc["ArchiveII_famfold"]
    check(int(f.OV1) == 0 and int(f.OV2) == 0,
          f"leave-one-family-out: {int(f.OV1)} and {int(f.OV2)}")

    print()
    if failures:
        print(f"{len(failures)} check(s) FAILED:")
        for m in failures:
            print("  -", m)
        return 1
    print("all overlap counts verified by an independent recount")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
