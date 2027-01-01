#!/usr/bin/env python
"""Round 4 §3-4: the retraining contrasts, paired per test RNA.

Why this exists beside ``archiveii_retrain.py``
-----------------------------------------------
That script records one mean F1 a run.  Differencing two means gives a point
estimate and nothing else, and with three training seeds an arm's spread is
of the same size as the effects being measured -- arm B's three seeds span
0.031 while the total drop is 0.027.  A difference of means over three seeds
therefore cannot say whether a contrast is separated from noise.

Every run wrote ``preds_test.csv`` over the same fixed 773 test RNAs, so the
contrasts can be paired where the pairing is informative: per RNA.  Each arm's
score for an RNA is its mean F1 over the three training seeds -- the seed is a
nuisance parameter here, not a replicate -- and the contrast is then a paired
difference over RNAs with the Rfam family as the resampling unit, which is the
inference ``docs/analysis_plan.md`` fixes for every other comparison in the
project.  Using the same machinery keeps this contrast comparable with them.

What the interval does and does not cover
-----------------------------------------
It covers sampling of test RNAs, clustered by family.  It does not cover
training-seed variation: three seeds are too few to bootstrap, and averaging
them into the per-RNA score means the interval is conditional on this set of
seeds.  The per-seed differences are written out beside the pooled ones so
that the seed spread stays visible rather than being hidden inside a mean.

Scoring is ``rba5.rnallm.f1_strict``, the scorer copied verbatim from the
benchmarking paper's own repository, so these numbers sit on the same scale as
the published ones.
"""
from __future__ import annotations

import ast
import csv
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from rba5 import rnallm, stats  # noqa: E402

RUNS = pathlib.Path("/data/rba5/ablation/archiveii_onehot")
TAB = ROOT / "results" / "tables"
OUT = TAB / "ablation"

ARMS = ["A", "B", "C", "D", "E"]
SEEDS = [1, 2, 3]
FOLD = 0
RSEED = 1

# (name, minuend, subtrahend, what it estimates)
CONTRASTS = [
    ("A-B", "A", "B", "total drop when the duplicates are removed"),
    ("A-C", "A", "C", "the effect of simply having less data"),
    ("C-B", "C", "B", "duplicate-specific effect, against the random control"),
    ("E-B", "E", "B", "duplicate-specific effect, against the matched control"),
    ("A-D", "A", "D", "the cost of removing everything above 0.80 identity"),
]


def pairs_of(text: str) -> set[tuple[int, int]]:
    return {tuple(p) for p in ast.literal_eval(text)}


def score_run(arm: str, seed: int) -> dict[str, float]:
    """Per-RNA F1 for one run, scored exactly as the retraining script does."""
    wd = RUNS / f"fold{FOLD}_{arm}_rseed{RSEED}_tseed{seed}"
    pred = pd.read_csv(wd / "preds_test.csv").set_index("id")
    ref = pd.read_csv(wd / "test.csv").set_index("id")
    out: dict[str, float] = {}
    for rid in ref.index:
        if rid not in pred.index:
            continue
        _r, _p, f1 = rnallm.f1_strict(
            pairs_of(pred.loc[rid, "base_pairs"]),
            pairs_of(ref.loc[rid, "base_pairs"]),
        )
        out[rid] = f1
    return out


def rfam_map() -> dict[str, str]:
    """Rfam family per RNA id, from the tables the rest of the audit uses."""
    fam: dict[str, str] = {}
    for path in sorted((TAB / "rfam").glob("rfam_*.tsv")):
        df = pd.read_csv(path, sep="\t")
        for rid, acc in zip(df.rna_id, df.rfam_acc):
            if isinstance(acc, str) and acc:
                fam.setdefault(str(rid), acc)
    return fam


def main() -> int:
    per_seed: dict[tuple[str, int], dict[str, float]] = {}
    for arm in ARMS:
        for seed in SEEDS:
            wd = RUNS / f"fold{FOLD}_{arm}_rseed{RSEED}_tseed{seed}"
            if not (wd / "preds_test.csv").exists():
                print(f"missing: {wd.name}")
                continue
            per_seed[(arm, seed)] = score_run(arm, seed)
            print(f"{wd.name}: {len(per_seed[(arm, seed)])} RNAs scored")

    have = {arm for arm in ARMS if all((arm, s) in per_seed for s in SEEDS)}
    if not have:
        print("no arm has all three seeds; nothing to contrast")
        return 1

    # Per-RNA score of an arm: the mean over its three training seeds.
    pooled: dict[str, dict[str, float]] = {}
    for arm in sorted(have):
        ids = set.intersection(*(set(per_seed[(arm, s)]) for s in SEEDS))
        pooled[arm] = {
            i: sum(per_seed[(arm, s)][i] for s in SEEDS) / len(SEEDS) for i in ids
        }

    fam = rfam_map()
    rows = []
    for name, x, y, what in CONTRASTS:
        if x not in pooled or y not in pooled:
            print(f"skip {name}: an arm is missing a seed")
            continue
        ids = sorted(set(pooled[x]) & set(pooled[y]))
        a = {i: pooled[x][i] for i in ids}
        b = {i: pooled[y][i] for i in ids}
        clusters = {i: fam.get(i, "unknown") for i in ids}
        res = stats.paired_difference(a, b, clusters, seed=20270101)
        per = {
            f"diff_seed{s}": round(
                sum(per_seed[(x, s)][i] - per_seed[(y, s)][i] for i in ids) / len(ids), 9)
            for s in SEEDS
        }
        rows.append({
            "contrast": name,
            "estimand": what,
            "n_test": len(ids),
            "n_family_clusters": len({c for c in clusters.values() if c != "unknown"}),
            "n_unknown_family": sum(1 for c in clusters.values() if c == "unknown"),
            # Named by role rather than by arm letter, so every contrast has
            # the same columns and the file stays one rectangular table.
            "arm_minuend": x,
            "arm_subtrahend": y,
            "mean_f1_minuend": round(sum(a.values()) / len(a), 9),
            "mean_f1_subtrahend": round(sum(b.values()) / len(b), 9),
            "difference": round(res["diff"], 9),
            "ci_low": round(res["ci_low"], 9),
            "ci_high": round(res["ci_high"], 9),
            "excludes_zero": res["excludes_zero"],
            "wins": res["wins"],
            "losses": res["losses"],
            "ties": res["ties"],
            **per,
        })
        print(f"{name}: {rows[-1]['difference']:+.6f} "
              f"[{rows[-1]['ci_low']:+.6f}, {rows[-1]['ci_high']:+.6f}] "
              f"{'supported' if rows[-1]['excludes_zero'] else 'interval spans zero'}")

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "archiveii_onehot_contrasts.tsv"
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path.relative_to(ROOT)}")

    # Arm means per seed, so the seed spread is on record beside the contrasts.
    marks = []
    for arm in sorted(have):
        for s in SEEDS:
            v = per_seed[(arm, s)]
            marks.append({"arm": arm, "training_seed": s, "n_test": len(v),
                          "mean_f1": round(sum(v.values()) / len(v), 9)})
    path2 = OUT / "archiveii_onehot_by_seed.tsv"
    with path2.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(marks[0]), delimiter="\t")
        w.writeheader()
        w.writerows(marks)
    print(f"wrote {path2.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
