#!/usr/bin/env python
"""Test RNAs cut into disjoint identity bands, crossed with family relation.

Round 5 §7.  ``rnallm_strata.py`` answers "what is left when the related test
RNAs are dropped", which is a nested question: its stratum C contains
stratum B.  This answers a different one --- "what does each method score on
test RNAs whose closest training relative is in *this* band and no other"
--- so the bands here partition the test set and the rows add up.

The bands, by maximum identity to any training RNA:

    exact_same_structure      an identical training sequence, same pairs
    exact_diff_structure      an identical training sequence, different pairs
    id_90_100, id_80_90, id_70_80, id_60_70, id_below_60

crossed with whether a training RNA shares the test RNA's Rfam family, only
its clan, or neither.

The second output is the one §7 asks for by name: every test RNA whose
sequence appears verbatim in the training set under a *different* reference
structure, with what differs.  These are not model errors.  They are the
benchmark disagreeing with itself, and they put a ceiling on every score
computed against it: a method that reproduces one annotation is marked wrong
for the other, and no method can satisfy both.

Usage::

    python scripts/audit/identity_bands.py
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from rba5 import rnallm, stats  # noqa: E402

PRED = ROOT / "results" / "predictions" / "rnallm"
OUT = ROOT / "results" / "tables" / "bands"

BANDS = [
    ("exact_same_structure", "identical training sequence, same pairs"),
    ("exact_diff_structure", "identical training sequence, different pairs"),
    ("id_90_100", "closest training relative 0.90 to <1.00"),
    ("id_80_90", "closest training relative 0.80 to <0.90"),
    ("id_70_80", "closest training relative 0.70 to <0.80"),
    ("id_60_70", "closest training relative 0.60 to <0.70"),
    ("id_below_60", "closest training relative below 0.60"),
]

#: setting -> the published per-sequence table to fold in, if there is one
PUBLISHED = {
    "sincfold_ArchiveII_seqwise":
        ROOT / "results" / "tables" / "sincfold" /
        "per_sequence_sincfold_ArchiveII_seqwise.tsv",
}


def band_of(row) -> str:
    """Which band one test RNA falls in.

    ``exact_hit`` and ``exact_f1`` come from B_exact, which answers only when
    a byte-identical training sequence exists and never consults the
    reference to decide; so ``exact_f1 == 1`` is the two annotations agreeing
    and anything less is them disagreeing.
    """
    if row["exact_hit"]:
        return "exact_same_structure" if row["exact_f1"] >= 1.0 \
            else "exact_diff_structure"
    v = row["max_identity"]
    if v != v:
        return "id_below_60"
    for lo, hi, name in ((0.90, 1.00, "id_90_100"), (0.80, 0.90, "id_80_90"),
                         (0.70, 0.80, "id_70_80"), (0.60, 0.70, "id_60_70")):
        if lo <= v < hi:
            return name
    return "id_below_60" if v < 0.60 else "id_90_100"


def load_setting(setting: str) -> pd.DataFrame:
    frames = []
    for fold in rnallm.SETTINGS[setting]["folds"]:
        tag = setting + ("" if fold is None else f"_{fold}")
        p = PRED / f"{tag}.tsv.gz"
        if p.exists():
            frames.append(pd.read_csv(p, sep="\t").assign(fold=fold))
    if not frames:
        return pd.DataFrame()
    d = pd.concat(frames, ignore_index=True)

    b1f = d[d.method == "B1f"].set_index("rna_id")
    ex = d[d.method == "B_exact"].set_index("rna_id")
    wide = pd.DataFrame(index=b1f.index)
    wide["max_identity"] = b1f.nn_identity
    wide["nn_template"] = b1f.nn_template
    wide["fold"] = b1f.fold
    wide["exact_hit"] = False
    wide["exact_f1"] = float("nan")
    wide["exact_template"] = ""
    common = wide.index.intersection(ex.index)
    answered = ex.loc[common][ex.loc[common].abstained == 0]
    wide.loc[answered.index, "exact_hit"] = True
    wide.loc[answered.index, "exact_f1"] = answered.f1
    wide.loc[answered.index, "exact_template"] = answered.nn_template
    for m in ("B1", "B1f"):
        g = d[d.method == m].set_index("rna_id")
        wide[m] = g.f1.reindex(wide.index)
    wide["band"] = wide.apply(band_of, axis=1)
    wide["family"] = [i.split("_")[0] for i in wide.index]
    return wide


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", nargs="*",
                    default=["sincfold_ArchiveII_seqwise", "ArchiveII_famfold",
                             "RNAstralign_kfold"])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    band_rows, conflicts = [], []
    for setting in args.settings:
        wide = load_setting(setting)
        if wide.empty:
            print(f"{setting}: no predictions, skipping")
            continue
        methods = {"B1": wide.B1, "B1f": wide.B1f}
        pub = PUBLISHED.get(setting)
        if pub and pub.exists():
            ps = pd.read_csv(pub, sep="\t")
            for m, g in ps.groupby("method"):
                methods[m] = g.set_index("rna_id").f1.reindex(wide.index)

        print(f"\n=== {setting} ({len(wide)} test RNAs) ===")
        for band, desc in BANDS:
            sel = wide[wide.band == band]
            if sel.empty:
                continue
            line = f"  {band:22s} n={len(sel):6d}"
            for m, series in methods.items():
                v = series.loc[sel.index].dropna()
                if v.empty:
                    continue
                band_rows.append({
                    "setting": setting, "band": band, "band_desc": desc,
                    "method": m, "n": len(v),
                    "n_family": sel.family.nunique(),
                    "mean_f1": round(float(v.mean()), 9),
                    "median_f1": round(float(v.median()), 9),
                })
                if m in ("B1f", "sincFold", "TU-Fold"):
                    line += f"  {m}={v.mean():.4f}"
            print(line)

        # Every conflicting annotation, not a sample of them.
        for rid, r in wide[wide.band == "exact_diff_structure"].iterrows():
            conflicts.append({
                "setting": setting, "fold": r.fold, "test_id": rid,
                "train_id": r.exact_template,
                "f1_between_annotations": round(float(r.exact_f1), 9),
                "test_family": rid.split("_")[0],
                "train_family": str(r.exact_template).split("_")[0],
                "same_family": rid.split("_")[0] == str(r.exact_template).split("_")[0],
            })

    pd.DataFrame(band_rows).to_csv(OUT / "identity_bands.tsv", sep="\t", index=False)
    cdf = pd.DataFrame(conflicts)
    cdf.to_csv(OUT / "annotation_conflicts.tsv", sep="\t", index=False)
    print(f"\n{len(cdf)} identical sequences with disagreeing reference structures")
    if not cdf.empty:
        print("  by setting: " + ", ".join(
            f"{k}={v}" for k, v in Counter(cdf.setting).items()))
        print(f"  same family on both sides: {int(cdf.same_family.sum())} "
              f"of {len(cdf)}")
        print(f"  agreement between the two annotations: "
              f"mean F1 {cdf.f1_between_annotations.mean():.4f}, "
              f"min {cdf.f1_between_annotations.min():.4f}")
    print(f"wrote {(OUT / 'identity_bands.tsv').relative_to(ROOT)} and "
          f"{(OUT / 'annotation_conflicts.tsv').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
