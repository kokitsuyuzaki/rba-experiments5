#!/usr/bin/env python
"""The train-test overlap ladder, for every audited benchmark.

What this counts
----------------
For each evaluation setting, every test RNA is classified by the strongest
relationship it has to *that setting's own training set*.  The rungs are:

====  =====================================================================
OV0   the same id appears in the training set
OV1   a training RNA has a byte-identical sequence
OV2   a training RNA has the identical sequence *and* the identical pairs
OV3   a training RNA has the identical sequence but *different* pairs
OV4   maximum global identity to the training set >= 0.90
OV5   maximum global identity >= 0.80
OV6   maximum global identity >= 0.70
OV7   a training RNA is in the same Rfam family
OV8   a training RNA is in the same Rfam clan
OV9   a correct predicted pair traces to a shared consensus column
====  =====================================================================

Why ``OV`` and not ``L``
------------------------
``docs/analysis_plan.md`` §7 already fixes the meaning of ``L1``-``L10``
(L1 exact sequence, L2 maximum identity, L4 same family, L5 same clan, and so
on), and that numbering is cited in the manuscripts.  Round 4 asked for a
ladder whose numbers run L0-L9 with different contents, which would collide.
The standing instruction is to keep the existing classification and extend
it, so these rungs get their own ``OV`` prefix and the mapping to the old
codes is recorded in ``docs/amendments.md``.  No existing number changes
meaning.

The rungs are *not* mutually exclusive and are not summed into a single
leakage score: §7 of the plan forbids that.  OV2 and OV3 partition OV1.

What this does not claim
------------------------
Overlap is not misconduct.  A test RNA having a close relative in the
training set is the ordinary condition of this field; the point of counting
it is to say what a benchmark measures, not to accuse anyone.  Only OV2 --
the same sequence carrying the same answer -- is label exposure in the strict
sense, and even then the published split may have been built before the
duplicate was known.

Usage::

    python scripts/audit/leakage_ladder.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from rba5 import rnallm  # noqa: E402

PRED = ROOT / "results" / "predictions" / "rnallm"
OUT = ROOT / "results" / "tables"

#: How the old plan's codes line up with these rungs, for the amendment.
CODE_MAP = {
    "OV0": "new (same id)",
    "OV1": "L1 exact sequence",
    "OV2": "L1 sub-type 'sequence and structure both identical'",
    "OV3": "L1 sub-type 'sequence identical, annotation differs'",
    "OV4": "L2 maximum identity, thresholded at 0.90",
    "OV5": "L2 thresholded at 0.80",
    "OV6": "L2 thresholded at 0.70",
    "OV7": "L4 same Rfam family",
    "OV8": "L5 same Rfam clan",
    "OV9": "A-13 shared consensus provenance",
}


def rfam_map() -> dict[str, tuple[str, str]]:
    """``id -> (family, clan)`` from the Rfam 15.2 annotation tables."""
    out: dict[str, tuple[str, str]] = {}
    for path in sorted((OUT / "rfam").glob("rfam_*.tsv")):
        df = pd.read_csv(path, sep="\t")
        for rid, fam, clan in zip(df.rna_id, df.rfam_acc, df.get("clan_acc", "")):
            out[rid] = (
                "" if pd.isna(fam) else str(fam),
                "" if pd.isna(clan) else str(clan),
            )
    return out


def ladder_for(setting: str, fold, rfam: dict[str, tuple[str, str]]) -> dict:
    cfg = rnallm.SETTINGS[setting]
    ref = rnallm.load_sequences(cfg["dataset"], rnallm.setting_repo(setting))
    test_ids, train_ids = rnallm.split_ids(setting, fold)

    train = ref.loc[train_ids]
    test = ref.loc[test_ids]

    train_id_set = set(train_ids)
    train_seq = set(train.sequence)
    train_seq_struct = set(zip(train.sequence, train.base_pairs))
    train_fams = {rfam.get(i, ("", ""))[0] for i in train_ids} - {""}
    train_clans = {rfam.get(i, ("", ""))[1] for i in train_ids} - {""}

    # Maximum identity to the training set comes from the exhaustive 1-NN
    # search, so it is exact rather than estimated.
    tag = setting + ("" if fold is None else f"_{fold}")
    nn_path = PRED / f"{tag}.tsv.gz"
    nn = {}
    if nn_path.exists():
        d = pd.read_csv(nn_path, sep="\t")
        d = d[d.method == "B1f"]
        nn = dict(zip(d.rna_id, d.nn_identity))

    row = {
        "setting": setting,
        "fold": "" if fold is None else fold,
        "n_test": len(test_ids),
        "n_train": len(train_ids),
        "n_test_unique_seq": test.sequence.nunique(),
    }
    counts = dict.fromkeys(CODE_MAP, 0)
    counts["OV9"] = ""  # computed elsewhere, per benchmark, not per fold

    for rid, seq, bps in zip(test.index, test.sequence, test.base_pairs):
        if rid in train_id_set:
            counts["OV0"] += 1
        if seq in train_seq:
            counts["OV1"] += 1
            if (seq, bps) in train_seq_struct:
                counts["OV2"] += 1
            else:
                counts["OV3"] += 1
        ident = nn.get(rid)
        if ident is not None and not pd.isna(ident):
            if ident >= 0.90:
                counts["OV4"] += 1
            if ident >= 0.80:
                counts["OV5"] += 1
            if ident >= 0.70:
                counts["OV6"] += 1
        fam, clan = rfam.get(rid, ("", ""))
        if fam and fam in train_fams:
            counts["OV7"] += 1
        if clan and clan in train_clans:
            counts["OV8"] += 1

    row.update(counts)
    for k in ("OV0", "OV1", "OV2", "OV3", "OV4", "OV5", "OV6", "OV7", "OV8"):
        row[f"{k}_share"] = round(counts[k] / len(test_ids), 6) if test_ids else ""
    row["n_rfam_annotated"] = sum(1 for i in test_ids if rfam.get(i, ("", ""))[0])
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", nargs="*", default=list(rnallm.SETTINGS))
    args = ap.parse_args()

    rfam = rfam_map()
    print(f"Rfam annotation available for {len(rfam)} ids\n")

    rows = []
    for setting in args.settings:
        for fold in rnallm.SETTINGS[setting]["folds"]:
            r = ladder_for(setting, fold, rfam)
            rows.append(r)
            print(f"{r['setting']:>18} {str(r['fold']):>10}  n={r['n_test']:5d}  "
                  f"OV1={r['OV1']:5d} ({r['OV1_share']:.4f})  OV2={r['OV2']:5d}  "
                  f"OV3={r['OV3']:3d}  OV4={r['OV4']:5d}  OV7={r['OV7']:5d}")

    df = pd.DataFrame(rows)

    # Per-setting totals, which is what the paper's table reports.
    tot = []
    for setting, g in df.groupby("setting", sort=False):
        t = {"setting": setting, "n_folds": len(g), "n_test": int(g.n_test.sum()),
             "n_train_per_fold": int(g.n_train.iloc[0])}
        for k in CODE_MAP:
            if k == "OV9":
                continue
            t[k] = int(g[k].sum())
            t[f"{k}_share"] = round(t[k] / t["n_test"], 6)
        tot.append(t)
    totals = pd.DataFrame(tot)

    df.to_csv(OUT / "exact_overlap_audit.tsv", sep="\t", index=False)
    totals.to_csv(OUT / "exact_overlap_by_setting.tsv", sep="\t", index=False)

    print("\n=== by setting ===")
    print(totals[["setting", "n_test", "OV1", "OV1_share", "OV2", "OV2_share",
                  "OV4", "OV7", "OV8"]].to_string(index=False))
    print(f"\nwrote {OUT / 'exact_overlap_audit.tsv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
