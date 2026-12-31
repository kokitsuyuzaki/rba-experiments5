#!/usr/bin/env python3
"""Build the training-set variants for the removal experiment (Phase 8).

The test set never changes.  What changes is which training RNAs are allowed to
remain, and the point of the design is the third arm:

  A  the original training set
  B  near relatives of the test set removed
  C  the same *number* of training RNAs removed at random

A - B is the whole drop.  C - B is the part of the drop that shrinking the
training set cannot explain, which is the quantity the analysis plan names as
the estimate of what removing relatives actually costs.  The random arm is
matched on count and, where asked, stratified on length, GC content and source
database so that it removes comparable RNAs rather than merely as many.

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


def stratum(rna, source: str) -> tuple:
    """Coarse bins for matching the random arm: length decile, GC bin, source."""
    length_bin = min(int(rna.length / 50), 10)
    gc_bin = min(int(rna.gc * 10), 9)
    return (length_bin, gc_bin, source)


def matched_random_removal(
    keep_pool: list[str], removed: set[str], strata: dict[str, tuple], rng: random.Random
) -> set[str]:
    """Remove as many RNAs at random, matching the removed set's strata where possible."""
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

    strata = {k: stratum(v, train_fam.get(k, ("unknown", "unknown"))[0]) for k, v in train.items()}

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
            "built": built,
            "reason": "" if built else f"only {len(keep)} training RNAs would remain",
        })
        if not built or not removed:
            continue
        for seed in args.seeds:
            rng = random.Random(seed * 1000003 + abs(hash(name)) % 1000003)
            rnd = matched_random_removal(sorted(full), removed, strata, rng)
            keep_c = full - rnd
            write_list(f"{name}_C_seed{seed}", keep_c)
            report.append({
                "condition": name, "arm": "C", "seed": seed, "n_removed": len(rnd),
                "n_remaining": len(keep_c), "removal_fraction": round(len(rnd) / len(full), 4),
                "n_families_remaining": len({train_fam.get(k, ("unknown",))[0] for k in keep_c} - {"unknown"}),
                "n_unassigned_remaining": sum(1 for k in keep_c if train_fam.get(k, ("unknown",))[0] == "unknown"),
                "built": True, "reason": "",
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
