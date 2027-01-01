#!/usr/bin/env python
"""The overlap ladder for BPfold's five test sets.

Same rungs and same meaning as ``scripts/audit/leakage_ladder.py``; separate
script only because BPfold's data are bpseq directories rather than the CSV
tables the sinc-lab repositories use.  The training set is the 12,783
structures ``data_index.yaml`` names, which is the set BPfold actually
trained on and therefore the set its test RNAs must be compared against.

Results are appended to the same two tables so the figure and the manuscript
read one file.

Usage::

    python scripts/audit/leakage_ladder_bpfold.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "audit"))

from bpfold_baselines import TRAIN_DIRS  # noqa: E402
from bpfold_tier_c import REF_DIR, TESTSETS, collect  # noqa: E402
from leakage_ladder import CODE_MAP, rfam_map  # noqa: E402

PRED = ROOT / "results" / "predictions" / "bpfold"
OUT = ROOT / "results" / "tables"


def main() -> int:
    rfam = rfam_map()

    print("=== loading BPfold's training set ===")
    tseq: dict[str, str] = {}
    tpair: dict[str, tuple] = {}
    for name, directory, expected in TRAIN_DIRS:
        got = collect(directory)
        print(f"  {name}: {len(got)} (expected {expected})")
        for rid, (seq, bp) in got.items():
            tseq.setdefault(rid, seq)
            tpair.setdefault(rid, tuple(map(tuple, bp)))
    print(f"  total {len(tseq)}")

    train_seqs = set(tseq.values())
    train_seq_struct = {(tseq[i], tpair[i]) for i in tseq}
    train_ids = set(tseq)
    train_fams = {rfam.get(i, ("", ""))[0] for i in train_ids} - {""}
    train_clans = {rfam.get(i, ("", ""))[1] for i in train_ids} - {""}

    rows = []
    for name in TESTSETS:
        rdir = REF_DIR / TESTSETS[name]["ref"]
        if not rdir.exists():
            continue
        refs = collect(rdir)
        setting = f"bpfold_{name}"

        nn = {}
        p = PRED / f"{name}.tsv.gz"
        if p.exists():
            d = pd.read_csv(p, sep="\t")
            d = d[d.method == "B1f"]
            nn = dict(zip(d.rna_id, d.nn_identity))

        counts = dict.fromkeys(CODE_MAP, 0)
        counts["OV9"] = ""
        for rid, (seq, bp) in refs.items():
            if rid in train_ids:
                counts["OV0"] += 1
            if seq in train_seqs:
                counts["OV1"] += 1
                if (seq, tuple(map(tuple, bp))) in train_seq_struct:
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

        n = len(refs)
        row = {"setting": setting, "n_folds": 1, "n_test": n,
               "n_train_per_fold": len(tseq)}
        for k in CODE_MAP:
            if k == "OV9":
                continue
            row[k] = counts[k]
            row[f"{k}_share"] = round(counts[k] / n, 6)
        rows.append(row)
        print(f"  {setting:>26} n={n:6d}  OV1={counts['OV1']:5d} "
              f"({counts['OV1']/n:.4f})  OV2={counts['OV2']:5d}  OV7={counts['OV7']:6d}")

    new = pd.DataFrame(rows)
    path = OUT / "exact_overlap_by_setting.tsv"
    old = pd.read_csv(path, sep="\t")
    merged = pd.concat([old[~old.setting.isin(new.setting)], new], ignore_index=True)
    merged.to_csv(path, sep="\t", index=False)
    print(f"\nwrote {path} ({len(merged)} settings)")

    # --- the dictionary baseline's reach on these settings ---------------
    drows = []
    for name in TESTSETS:
        p = PRED / f"{name}.tsv.gz"
        if not p.exists():
            continue
        d = pd.read_csv(p, sep="\t")
        b = d[d.method == "B_exact"]
        if b.empty:
            continue
        n = len(b)
        covered = b[b.abstained == 0]
        cov = len(covered)
        f1 = pd.to_numeric(covered.f1, errors="coerce")
        drows.append({
            "setting": f"bpfold_{name}", "n_test": n, "n_covered": cov,
            "coverage": round(cov / n, 6),
            "mean_f1_on_covered": round(f1.mean(), 9) if cov else "",
            "median_f1_on_covered": round(f1.median(), 9) if cov else "",
            "perfect_on_covered": int((f1 == 1.0).sum()) if cov else 0,
        })
    if drows:
        dnew = pd.DataFrame(drows)
        dpath = OUT / "exact_dictionary_baseline.tsv"
        dold = pd.read_csv(dpath, sep="\t")
        # Drop any rows an earlier run wrote under a mangled name: a
        # ".tsv.gz" path's ``stem`` still ends in ".tsv", so a setting could
        # have been recorded as "bpfold_PDB_test.tsv".
        dold = dold[~dold.setting.str.endswith(".tsv")]
        dmerged = pd.concat([dold[~dold.setting.isin(dnew.setting)], dnew],
                            ignore_index=True)
        dmerged.to_csv(dpath, sep="\t", index=False)
        print(f"wrote {dpath}")
        print(dmerged.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
