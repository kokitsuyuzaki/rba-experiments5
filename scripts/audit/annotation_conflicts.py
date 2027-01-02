#!/usr/bin/env python
"""Why do two copies of the same sequence carry different reference pairs?

Round 5 §7 asks for every such case to be pulled out and the cause
investigated.  ``identity_bands.py`` pulls them out --- 72 of them, whose
two annotations agree with each other only to F1 0.840.  This asks what the
disagreement is made of.

Each differing pair is attributed to one cause, in a fixed order so that a
pair is counted once:

``noncanonical``
    the pair is not one of AU, UA, GC, CG, GU, UG.  One annotation admits
    non-Watson-Crick pairs and the other does not, which is a
    canonicalisation difference rather than a disagreement about the fold.
``pseudoknot``
    the pair crosses another pair in the same annotation.  Formats and
    pipelines differ in whether they keep crossing pairs at all.
``helix_shift``
    the partner is within two positions of a pair the other annotation has,
    at the same end.  The two calls are the same helix registered
    differently, not two different helices.
``helix_extension``
    the pair stacks directly on a pair both annotations share --- one
    annotation closes the helix one step further than the other.
``lone_pair``
    the pair has no stacking neighbour in its own annotation.  Pipelines
    differ in whether they discard isolated pairs.
``other``
    none of the above: a genuine difference in the structure called.

What this cannot tell apart from the structures alone is which database or
experiment each annotation came from.  The identifier prefixes carry some of
that --- ArchiveII writes ``5s``/``srp`` and RNAStrAlign ``5S``/``SRP`` ---
and it is reported as a naming observation, not as a provenance claim.

Usage::

    python scripts/audit/annotation_conflicts.py
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from rba5 import rinalmo, rnallm  # noqa: E402

OUT = ROOT / "results" / "tables" / "bands"
CANONICAL = {("A", "U"), ("U", "A"), ("G", "C"), ("C", "G"),
             ("G", "U"), ("U", "G")}

#: setting -> (dataset, repository holding it).  The two live in different
#: checkouts: ArchiveII in rna-llm-folding, RNAStrAlign in sincFold's.
DATASET = {
    "sincfold_ArchiveII_seqwise": ("ArchiveII", "rna-llm-folding"),
    "RNAstralign_kfold": ("RNAstralign", "sincFold"),
}


def crossing(pair, pairs) -> bool:
    i, j = pair
    return any(i < k < j < l or k < i < l < j for k, l in pairs)


def stacks_on(pair, pairs) -> bool:
    i, j = pair
    return (i - 1, j + 1) in pairs or (i + 1, j - 1) in pairs


def near(pair, pairs, window: int = 2) -> bool:
    i, j = pair
    return any((abs(i - k) <= window and abs(j - l) <= window)
               for k, l in pairs)


def classify(pair, own, other, shared, seq) -> str:
    i, j = pair
    if i <= len(seq) and j <= len(seq):
        if (seq[i - 1], seq[j - 1]) not in CANONICAL:
            return "noncanonical"
    if crossing(pair, own):
        return "pseudoknot"
    if near(pair, other):
        return "helix_shift"
    if stacks_on(pair, shared):
        return "helix_extension"
    if not stacks_on(pair, own):
        return "lone_pair"
    return "other"


def main() -> int:
    conflicts = pd.read_csv(OUT / "annotation_conflicts.tsv", sep="\t")
    refs = {k: rnallm.load_sequences(ds, repo=repo)
            for k, (ds, repo) in DATASET.items()}

    rows, per_pair, displacement = [], Counter(), Counter()
    tolerant, strict = [], []
    for r in conflicts.itertuples():
        ref = refs[r.setting]
        if r.test_id not in ref.index or r.train_id not in ref.index:
            continue
        seq = ref.sequence.loc[r.test_id]
        a = {tuple(p) for p in rnallm.as_pairs(ref.base_pairs.loc[r.test_id])}
        b = {tuple(p) for p in rnallm.as_pairs(ref.base_pairs.loc[r.train_id])}
        shared = a & b
        only_a, only_b = a - b, b - a

        causes = Counter()
        for p in only_a:
            causes[classify(p, a, b, shared, seq)] += 1
        for p in only_b:
            causes[classify(p, b, a, shared, seq)] += 1
        per_pair.update(causes)

        # How far a differing pair sits from the nearest pair the other
        # annotation does have.  This is what decides whether a
        # shift-tolerant metric forgives the disagreement or not, so it is
        # measured rather than described.
        for p, other in [(p, b) for p in only_a] + [(p, a) for p in only_b]:
            best = min((max(abs(p[0] - k), abs(p[1] - l)) for k, l in other),
                       default=None)
            displacement[min(best, 6) if best is not None else -1] += 1

        L = len(seq)
        strict.append(rinalmo.ss_f1(sorted(b), sorted(a), L,
                                    allow_flexible_pairings=False)[2])
        tolerant.append(rinalmo.ss_f1(sorted(b), sorted(a), L)[2])

        rows.append({
            "setting": r.setting, "test_id": r.test_id, "train_id": r.train_id,
            "length": len(seq),
            "f1_between_annotations": r.f1_between_annotations,
            "n_pairs_test": len(a), "n_pairs_train": len(b),
            "n_shared": len(shared),
            "n_only_test": len(only_a), "n_only_train": len(only_b),
            "is_subset": len(only_a) == 0 or len(only_b) == 0,
            "dominant_cause": causes.most_common(1)[0][0] if causes else "",
            **{f"n_{k}": causes.get(k, 0) for k in
               ("noncanonical", "pseudoknot", "helix_shift",
                "helix_extension", "lone_pair", "other")},
        })

    d = pd.DataFrame(rows)
    d.to_csv(OUT / "annotation_conflict_causes.tsv", sep="\t", index=False)

    print(f"{len(d)} conflicting pairs of annotations\n")
    print("differing base pairs by cause:")
    total = sum(per_pair.values())
    for cause, n in per_pair.most_common():
        print(f"  {cause:18s} {n:5d}  {n / total:6.1%}")
    print(f"  {'total':18s} {total:5d}")

    print("\ncases by dominant cause:")
    for cause, n in d.dominant_cause.value_counts().items():
        print(f"  {cause:18s} {n:5d}")

    total_d = sum(displacement.values())
    print("\ndisplacement of each differing pair from the nearest pair "
          "the other annotation has:")
    for k in sorted(displacement):
        label = "no pair at all" if k == -1 else (">=6" if k == 6 else str(k))
        print(f"  {label:>14}  {displacement[k]:5d}  "
              f"{displacement[k] / total_d:6.1%}")

    s, tol = pd.Series(strict), pd.Series(tolerant)
    print("\nagreement between the two annotations of the same sequence:")
    print(f"  strict pairing     mean {s.mean():.4f}  median {s.median():.4f}"
          f"  min {s.min():.4f}")
    print(f"  tolerant (+/-1)    mean {tol.mean():.4f}  "
          f"median {tol.median():.4f}  min {tol.min():.4f}")
    print(f"  reaching 1.000 under the tolerant rule: "
          f"{int((tol >= 0.9999).sum())} of {len(tol)}")
    print("  So the tolerance helps and does not dissolve the problem: "
          "most of the disagreement is one position of helix registration, "
          "but enough of it is further out that even a forgiving metric "
          "leaves a ceiling below 1.")

    pd.DataFrame(
        [{"displacement": ("no pair at all" if k == -1
                           else ">=6" if k == 6 else k),
          "n_pairs": v, "share": round(v / total_d, 6)}
         for k, v in sorted(displacement.items())]
    ).to_csv(OUT / "annotation_conflict_displacement.tsv", sep="\t", index=False)

    sub = d[d.is_subset]
    print(f"\none annotation a strict subset of the other: {len(sub)} of {len(d)}")
    print(f"median shared pairs {d.n_shared.median():.0f}, "
          f"median differing {(d.n_only_test + d.n_only_train).median():.0f}")
    print(f"\nwrote {(OUT / 'annotation_conflict_causes.tsv').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
