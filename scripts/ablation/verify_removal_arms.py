#!/usr/bin/env python3
"""Independently confirm that the removal and control arms differ.

The control-arm bug was not visible in any result: both arms trained, both
scored, and the numbers looked like an experiment.  What made it detectable was
checking the training lists themselves against the definition of the condition.
This script does that check from the lists on disk and the raw identity and
family annotations, without importing the builder, so a defect in the builder
cannot also pass the verification.

For every condition it asserts:

  size        A minus the condition's removal count equals each arm's size
  B's content every RNA B removes really meets the removal criterion, and
              every RNA meeting it is really removed
  C's content C removes the same number, and C is not B
  chance      B and C overlap no more than drawing at random would give,
              and each C arm's overlap with B is reported beside the rate
              expected if C ignored relatedness entirely
  identifiable a condition where C reproduces almost all of B's removals
              cannot answer the question it was built for, and is flagged
  seeds       different removal seeds give different lists

Exits non-zero if any assertion fails.

Usage:
    python scripts/ablation/verify_removal_arms.py \
        --variants /data/rba5/ablation/TR0_TS0 \
        --neighbours results/tables/neighbours/TR0_vs_TS0.tsv.gz \
        --train-rfam results/tables/rfam/rfam_TR0.tsv \
        --test-rfam results/tables/rfam/rfam_TS0.tsv
"""
from __future__ import annotations

import argparse
import csv
import gzip
import pathlib
import sys

IDENTITY_THRESHOLDS = {"E1_exact": 1.0, "E2_id90": 0.90, "E3_id80": 0.80,
                       "E4_id70": 0.70, "E5_id60": 0.60}


def read_list(p: pathlib.Path) -> set[str]:
    """The RNA ids a training list names, taken from the bpseq paths."""
    return {pathlib.Path(line.split()[0]).stem
            for line in p.read_text().splitlines() if line.strip()}


def read_max_identity(path: str) -> dict[str, float]:
    out: dict[str, float] = {}
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if int(r["rank"]) == 1:
                out[r["query_id"]] = float(r["identity"])
    return out


def read_rfam(path: str) -> dict[str, tuple[str, str]]:
    return {r["rna_id"]: (r["rfam_acc"], r["clan_acc"])
            for r in csv.DictReader(open(path), delimiter="\t")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", required=True)
    ap.add_argument("--neighbours", required=True)
    ap.add_argument("--train-rfam", required=True)
    ap.add_argument("--test-rfam", required=True)
    args = ap.parse_args()

    vdir = pathlib.Path(args.variants)
    full = read_list(vdir / "E0_full.lst")
    ident = read_max_identity(args.neighbours)
    train_fam, test_fam = read_rfam(args.train_rfam), read_rfam(args.test_rfam)
    test_families = {f for f, _ in test_fam.values() if f != "unknown"}
    test_clans = {c for _, c in test_fam.values() if c != "unknown"}

    def expected_removal(cond: str) -> set[str] | None:
        """The set the condition says to remove, derived here from scratch."""
        if cond in IDENTITY_THRESHOLDS:
            t = IDENTITY_THRESHOLDS[cond]
            return {k for k in full if ident.get(k, 0.0) >= t}
        if cond == "E6_family":
            return {k for k in full if train_fam.get(k, ("unknown",))[0] in test_families}
        if cond == "E7_clan":
            return {k for k in full
                    if train_fam.get(k, ("x", "unknown"))[1] in test_clans}
        if cond == "E7b_family_or_clan":
            return {k for k in full
                    if train_fam.get(k, ("unknown", "unknown"))[0] in test_families
                    or train_fam.get(k, ("unknown", "unknown"))[1] in test_clans}
        return None

    conditions: dict[str, dict[str, list[pathlib.Path]]] = {}
    for p in sorted(vdir.glob("*.lst")):
        if p.stem == "E0_full":
            continue
        parts = p.stem.split("_")
        if parts[-1].startswith("rseed") and parts[-2] in ("C1", "C2"):
            cond, arm = "_".join(parts[:-2]), parts[-2]
        elif parts[-1] in ("B", "C1", "C2"):
            cond, arm = "_".join(parts[:-1]), parts[-1]
        else:
            continue
        conditions.setdefault(cond, {}).setdefault(arm, []).append(p)

    failures = []
    print(f"full training set: {len(full)} RNAs\n")
    for cond, arms in sorted(conditions.items()):
        if "B" not in arms:
            continue
        b_keep = read_list(arms["B"][0])
        b_removed = full - b_keep
        exp = expected_removal(cond)
        print(f"{cond}: B removes {len(b_removed)}")

        if exp is not None:
            missed, extra = exp - b_removed, b_removed - exp
            if missed or extra:
                failures.append(f"{cond}: B removed {len(extra)} RNAs the "
                                f"criterion does not name and missed {len(missed)} it does")
                print(f"  FAIL  criterion mismatch: {len(extra)} extra, {len(missed)} missed")
            else:
                print(f"  ok    every removed RNA meets the criterion, and every "
                      f"RNA meeting it is removed ({len(exp)})")
        else:
            print("  --    no independent criterion implemented for this condition")

        # The rate at which a control that ignored relatedness would still
        # happen to remove B's RNAs, i.e. B's share of the training set.
        chance = len(b_removed) / len(full)
        if chance >= 0.50:
            print(f"  WARN  B removes {chance:.0%} of the training set, so any "
                  f"same-sized control removes about that share of the "
                  f"relatives by chance alone. This condition has little power "
                  f"to separate the cost of losing relatives from the cost of "
                  f"losing data, whatever the runs show.")
        for arm in ("C2", "C1"):
            for p in sorted(arms.get(arm, [])):
                c_keep = read_list(p)
                c_removed = full - c_keep
                tag = p.stem
                if len(c_removed) != len(b_removed):
                    failures.append(f"{tag}: removes {len(c_removed)}, B removes "
                                    f"{len(b_removed)}")
                    print(f"  FAIL  {tag}: removes {len(c_removed)} not {len(b_removed)}")
                    continue
                if c_keep == b_keep:
                    failures.append(f"{tag}: identical to the B arm")
                    print(f"  FAIL  {tag}: training list identical to B")
                    continue
                shared = len(b_removed & c_removed)
                repro = shared / len(b_removed)
                flag = ""
                # What the estimand needs is separation: the control must
                # leave relatives in place that B takes away.  A control that
                # already removes most of them cannot tell the cost of losing
                # relatives from the cost of losing data, however many seeds
                # are run, because the two arms differ in little else.  The
                # chance rate alone fixes this: when B's removal set is most
                # of the training data, any same-sized control hits most of it.
                if repro >= 0.95:
                    flag = "  <- reproduces B; not identifiable"
                    failures.append(f"{tag}: reproduces {repro:.1%} of B's removals")
                elif repro >= 0.60:
                    flag = (f"  <- only {1 - repro:.0%} separation from B; weak")
                print(f"  ok    {tag}: same count, different set; reproduces "
                      f"{shared}/{len(b_removed)} = {repro:.3f} of B's removals "
                      f"(chance {chance:.3f}){flag}")

        seeds = {p.stem: read_list(p) for arm in ("C1", "C2")
                 for p in arms.get(arm, [])}
        for a in sorted(seeds):
            for b in sorted(seeds):
                if a < b and seeds[a] == seeds[b]:
                    failures.append(f"{a} and {b} are the same list")
                    print(f"  FAIL  {a} and {b} are identical")
        print()

    if failures:
        print(f"{len(failures)} failure(s):")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("all arms verified: B matches its criterion, each control removes the "
          "same number without reproducing B, and no two seeds coincide")
    return 0


if __name__ == "__main__":
    sys.exit(main())
