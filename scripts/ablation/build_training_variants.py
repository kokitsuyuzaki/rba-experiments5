#!/usr/bin/env python3
"""Build the training-set variants for the removal experiment (Phase 8).

The test set never changes.  What changes is which training RNAs are allowed to
remain, and the point of the design is the third arm:

  A   the original training set
  B   near relatives of the test set removed
  C1  the same *number* of training RNAs removed uniformly at random
  C2  the same number removed at random, matched on length, GC and source DB

A - B is the whole drop.  C - B is the part of the drop that shrinking the
training set cannot explain, which is the quantity the analysis plan names as
the estimate of what removing relatives actually costs.  C2 is the primary
control and C1 the sensitivity analysis.

Two rules make the control a control, and both were broken in the first
version of this script (amendment A-08):

  * the matching variables are length, GC content and source database only.
    Family and clan are what the removal conditions are defined on, so
    matching on them makes the stratum predict removal: for E6 and E7, where a
    whole family or clan goes, the matched stratum contains nothing but
    removed RNAs and C comes back exactly equal to B.

C draws from the whole training set, so it overlaps B by chance -- that is
correct and expected, and is what makes C answer "what if the same amount of
data had gone, chosen without regard to relatedness".  Forcing C to avoid B
would be a different and worse experiment: where B removes most of the set,
there would not be enough left to draw a same-sized control from at all.

What has to be watched instead is how much of that overlap is forced.  When
relatives are most of the training set, a random removal of the same size
takes most of them too, and B and C stop being distinguishable.  The report
therefore carries, for every control, the overlap with B, the Jaccard index,
and how many relatives each arm still leaves behind; `identifiable` is false
when the control is equal to B or removes nearly as many relatives as B does,
and the condition is then reported as such rather than as a null result.

Removal conditions are evaluated independently, not as a nested ladder:
a training RNA can share a clan with a test RNA while sitting below 60%
identity to all of them, and vice versa, so each condition names its own set.

Usage:
    python scripts/ablation/build_training_variants.py \
        --train TR0 --test TS0 \
        --neighbours results/tables/neighbours/TR0_vs_TS0.tsv.gz \
        --train-rfam results/tables/rfam/rfam_TR0.tsv \
        --test-rfam results/tables/rfam/rfam_TS0.tsv \
        --outdir /data/rba5/variants/TR0_minus_TS0 --seeds 1 2 3
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import pathlib
import random
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from rba5 import datasets as ds  # noqa: E402

IDENTITY_CONDITIONS = [
    ("E1_exact", 1.0),
    ("E2_id90", 0.90),
    ("E3_id80", 0.80),
    ("E4_id70", 0.70),
    ("E5_id60", 0.60),
]


def read_max_identity(path: str) -> dict[str, float]:
    """train_id -> maximum identity to any test RNA (rank 1 of the reverse search)."""
    out: dict[str, float] = {}
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if int(row["rank"]) != 1:
                continue
            out[row["query_id"]] = float(row["identity"])
    return out


def read_rfam(path: str) -> dict[str, tuple[str, str]]:
    out = {}
    for row in csv.DictReader(open(path), delimiter="\t"):
        out[row["rna_id"]] = (row["rfam_acc"], row["clan_acc"])
    return out


def source_db(rna_id: str) -> str:
    """Database bpRNA took the record from, read off the id (bpRNA_CRW_15639).

    This is provenance, not taxonomy.  It is deliberately NOT the Rfam family:
    see the module docstring.
    """
    parts = rna_id.split("_")
    if rna_id.startswith("bpRNA_") and len(parts) > 2:
        return parts[1]
    return "OTHER"


def stratum(rna, source: str) -> tuple:
    """Coarse bins for matching the random arm: length bin, GC bin, source DB."""
    length_bin = min(int(rna.length / 50), 10)
    gc_bin = min(int(rna.gc * 10), 9)
    return (length_bin, gc_bin, source)


def uniform_random_removal(
    keep_pool: list[str], n: int, rng: random.Random
) -> set[str]:
    """C1: n RNAs drawn uniformly from the kept pool."""
    pool = sorted(keep_pool)
    rng.shuffle(pool)
    return set(pool[:n])


def matched_random_removal(
    keep_pool: list[str], removed: set[str], strata: dict[str, tuple], rng: random.Random
) -> set[str]:
    """C2: as many RNAs as B removed, matched on stratum, drawn from keep_pool.

    keep_pool is the whole training set: overlap with `removed` is by chance and
    is intended.  The caller reports how large that overlap turned out to be.
    """
    want: dict[tuple, int] = {}
    for r in removed:
        want[strata[r]] = want.get(strata[r], 0) + 1
    by_stratum: dict[tuple, list[str]] = {}
    for i in keep_pool:
        by_stratum.setdefault(strata[i], []).append(i)
    for v in by_stratum.values():
        rng.shuffle(v)

    picked: set[str] = set()
    shortfall = 0
    for st, n in sorted(want.items()):
        pool = by_stratum.get(st, [])
        take = pool[:n]
        picked.update(take)
        by_stratum[st] = pool[n:]
        shortfall += n - len(take)
    if shortfall:
        rest = [i for v in by_stratum.values() for i in v if i not in picked]
        rng.shuffle(rest)
        picked.update(rest[:shortfall])
    return picked


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--neighbours", required=True, help="reverse search: train queried against test")
    ap.add_argument("--train-rfam", required=True)
    ap.add_argument("--test-rfam", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--min-remaining", type=int, default=500,
                    help="conditions leaving fewer training RNAs than this are not built")
    args = ap.parse_args()

    train = ds.load(args.train)
    ident = read_max_identity(args.neighbours)
    missing = [k for k in train if k not in ident]
    if missing:
        raise SystemExit(f"{len(missing)} training RNAs absent from the neighbour table, e.g. {missing[:3]}")

    train_fam = read_rfam(args.train_rfam)
    test_fam = read_rfam(args.test_rfam)
    test_families = {f for f, _c in test_fam.values() if f != "unknown"}
    test_clans = {c for _f, c in test_fam.values() if c != "unknown"}

    # Matched on provenance, length and GC.  NOT on family or clan: those are
    # what removal is defined on, and matching on them makes C equal to B.
    strata = {k: stratum(v, source_db(k)) for k, v in train.items()}

    conditions: dict[str, set[str]] = {}
    for name, thr in IDENTITY_CONDITIONS:
        if name == "E1_exact":
            conditions[name] = {k for k, v in ident.items() if v >= 0.999999}
        else:
            conditions[name] = {k for k, v in ident.items() if v >= thr}
    # Unknown family or clan is never grounds for removal and never grounds for
    # keeping: an unassigned training RNA stays, and is flagged in the report.
    conditions["E6_family"] = {k for k in train if train_fam.get(k, ("unknown",))[0] in test_families}
    conditions["E7_clan"] = {k for k in train if train_fam.get(k, ("unknown", "unknown"))[1] in test_clans}
    # Clan removal alone leaves same-family training RNAs whose family has no
    # clan assigned, which is most of Rfam.  E7b is the union, and is the
    # condition that actually answers "no relatives of this test RNA's group".
    conditions["E7b_family_or_clan"] = conditions["E6_family"] | conditions["E7_clan"]

    outdir = pathlib.Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    report = []

    def write_list(name: str, keep: set[str]) -> pathlib.Path:
        path = outdir / f"{name}.lst"
        base = ds.EXTRACT / ds.REGISTRY[args.train][1]
        lines = []
        for k in sorted(keep):
            src = pathlib.Path(train[k].source)
            lines.append(str(src.relative_to(base)))
        path.write_text("\n".join(lines) + "\n")
        return path

    full = set(train)
    write_list("E0_full", full)
    report.append({
        "condition": "E0_full", "arm": "A", "seed": "", "n_removed": 0,
        "n_remaining": len(full), "removal_fraction": 0.0,
        "n_families_remaining": len({train_fam.get(k, ("unknown",))[0] for k in full} - {"unknown"}),
        "n_unassigned_remaining": sum(1 for k in full if train_fam.get(k, ("unknown",))[0] == "unknown"),
        "overlap_with_B": 0, "jaccard_with_B": 0.0,
        "relatives_remaining": 0, "relatives_reproduced": 0.0, "identifiable": True,
        "built": True, "reason": "",
    })

    for name, removed in conditions.items():
        keep = full - removed
        built = len(keep) >= args.min_remaining
        if built:
            write_list(f"{name}_B", keep)
        report.append({
            "condition": name, "arm": "B", "seed": "", "n_removed": len(removed),
            "n_remaining": len(keep), "removal_fraction": round(len(removed) / len(full), 4),
            "n_families_remaining": len({train_fam.get(k, ("unknown",))[0] for k in keep} - {"unknown"}),
            "n_unassigned_remaining": sum(1 for k in keep if train_fam.get(k, ("unknown",))[0] == "unknown"),
            "overlap_with_B": len(removed), "jaccard_with_B": 1.0,
            "relatives_remaining": 0, "relatives_reproduced": 1.0, "identifiable": True,
            "built": built,
            "reason": "" if built else f"only {len(keep)} training RNAs would remain",
        })
        if not built or not removed:
            continue
        # The control draws from the whole training set.  Its overlap with B is
        # incidental, and is measured below rather than prevented.
        pool = sorted(full)
        for seed in args.seeds:
            for arm, picker in (
                ("C2", lambda r: matched_random_removal(pool, removed, strata, r)),
                ("C1", lambda r: uniform_random_removal(pool, len(removed), r)),
            ):
                # Removal seed is derived from a STABLE digest of the condition
                # and arm, not from hash(), which Python randomises per process.
                # It is also kept distinct from the training seed, which the
                # trainer sets independently.
                tag = f"{name}|{arm}|{seed}".encode()
                rng = random.Random(int(hashlib.sha256(tag).hexdigest()[:16], 16))
                rnd = picker(rng)
                keep_c = full - rnd
                write_list(f"{name}_{arm}_rseed{seed}", keep_c)
                jac = len(removed & rnd) / len(removed | rnd)
                # How much of B's removal the control reproduces by chance.
                # At 1.0 the arms are the same experiment; near 1.0 the
                # contrast is too weak to carry a conclusion.
                reproduced = len(removed & rnd) / len(removed)
                report.append({
                    "condition": name, "arm": arm, "seed": seed, "n_removed": len(rnd),
                    "n_remaining": len(keep_c), "removal_fraction": round(len(rnd) / len(full), 4),
                    "n_families_remaining": len({train_fam.get(k, ("unknown",))[0] for k in keep_c} - {"unknown"}),
                    "n_unassigned_remaining": sum(1 for k in keep_c if train_fam.get(k, ("unknown",))[0] == "unknown"),
                    "overlap_with_B": len(removed & rnd),
                    "jaccard_with_B": round(jac, 4),
                    "relatives_remaining": len(removed - rnd),
                    "relatives_reproduced": round(reproduced, 4),
                    "identifiable": reproduced < 0.95,
                    "built": True,
                    "reason": "" if reproduced < 0.95 else (
                        f"control removes {reproduced:.1%} of B's relatives by chance: "
                        "relatives are too large a share of the training set for this "
                        "condition to be separated from data size"),
                })

    rep_path = outdir / "variants.tsv"
    with rep_path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(report[0]), delimiter="\t")
        w.writeheader()
        w.writerows(report)
    (outdir / "meta.json").write_text(json.dumps({
        "train": args.train, "test": args.test, "seeds": args.seeds,
        "n_test_families": len(test_families), "n_test_clans": len(test_clans),
        "identity_conditions": dict(IDENTITY_CONDITIONS),
    }, indent=2))
    print(f"wrote {rep_path}")
    for r in report:
        if r["arm"] in ("A", "B"):
            print(f"  {r['condition']:<12} {r['arm']}  removed {r['n_removed']:>6}  "
                  f"remaining {r['n_remaining']:>6}  families {r['n_families_remaining']:>5}  "
                  f"{'' if r['built'] else '[not built: ' + r['reason'] + ']'}")


if __name__ == "__main__":
    main()
