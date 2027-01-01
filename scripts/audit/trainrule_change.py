#!/usr/bin/env python
"""What taking validation out of sincFold's template pool changed (A-21).

Round 5 §2-1 asks for the before and after side by side: the baseline's
score, how many templates changed, the difference, the rank, and the
interval.  A correction that moves nothing is worth as much as one that
moves everything, and either way it has to be shown rather than asserted.

"Before" is the 1-NN run with the template pool ``partition != "test"`` ---
correct for Zablocki et al. and wrong for sincFold.  For ArchiveII
sequence-wise the before run is ``ArchiveII_kfold``, which is still live
because it remains correct for the paper that owns it; for RNAstralign it is
the copy kept in ``results/predictions/rnallm_legacy_trainvalid``.

Usage::

    python scripts/audit/trainrule_change.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from rba5 import rnallm, stats  # noqa: E402

PRED = ROOT / "results" / "predictions" / "rnallm"
LEGACY = ROOT / "results" / "predictions" / "rnallm_legacy_trainvalid"
OUT = ROOT / "results" / "tables" / "sincfold"

#: (label, before directory, before setting, after setting)
PAIRS = [
    ("ArchiveII sequence-wise", PRED, "ArchiveII_kfold", "sincfold_ArchiveII_seqwise"),
    ("RNAstralign 5-fold", LEGACY, "RNAstralign_kfold", "RNAstralign_kfold"),
]


def load(directory: Path, setting: str) -> pd.DataFrame:
    frames = []
    for fold in rnallm.SETTINGS[setting]["folds"]:
        tag = setting + ("" if fold is None else f"_{fold}")
        p = directory / f"{tag}.tsv.gz"
        if p.exists():
            frames.append(pd.read_csv(p, sep="\t"))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for label, bdir, bset, aset in PAIRS:
        before, after = load(bdir, bset), load(PRED, aset)
        if before.empty or after.empty:
            print(f"{label}: missing a side, skipping")
            continue
        for method in ("B1f", "B1", "B_exact"):
            b = before[before.method == method].set_index("rna_id")
            a = after[after.method == method].set_index("rna_id")
            common = sorted(set(b.index) & set(a.index))
            if not common:
                continue
            b, a = b.loc[common], a.loc[common]

            changed_template = int((b.nn_template.fillna("") !=
                                    a.nn_template.fillna("")).sum())
            answered_before = int((b.abstained == 0).sum())
            answered_after = int((a.abstained == 0).sum())
            both = [i for i in common
                    if b.abstained.loc[i] == 0 and a.abstained.loc[i] == 0]
            fam = {i: i.split("_")[0] for i in both}
            res = stats.paired_difference(
                {i: float(a.f1.loc[i]) for i in both},
                {i: float(b.f1.loc[i]) for i in both},
                fam, seed=20270103)
            rows.append({
                "setting": label, "method": method,
                "n_test": len(common),
                "n_answered_before": answered_before,
                "n_answered_after": answered_after,
                "n_template_changed": changed_template,
                "share_template_changed": round(changed_template / len(common), 9),
                "mean_f1_before": round(float(b[b.abstained == 0].f1.mean()), 9),
                "mean_f1_after": round(float(a[a.abstained == 0].f1.mean()), 9),
                "median_f1_before": round(float(b[b.abstained == 0].f1.median()), 9),
                "median_f1_after": round(float(a[a.abstained == 0].f1.median()), 9),
                "paired_diff_after_minus_before": round(res["diff"], 9),
                "ci_low": round(res["ci_low"], 9),
                "ci_high": round(res["ci_high"], 9),
                "excludes_zero": res["excludes_zero"],
                "n_family_clusters": res["n_cluster"],
            })
            print(f"{label} {method}: {changed_template} of {len(common)} templates "
                  f"changed, mean {rows[-1]['mean_f1_before']:.6f} -> "
                  f"{rows[-1]['mean_f1_after']:.6f} "
                  f"({res['diff']:+.6f} [{res['ci_low']:+.6f}, {res['ci_high']:+.6f}]"
                  f"{', supported' if res['excludes_zero'] else ''})")

    df = pd.DataFrame(rows)
    path = OUT / "trainrule_change.tsv"
    df.to_csv(path, sep="\t", index=False)
    print(f"wrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
