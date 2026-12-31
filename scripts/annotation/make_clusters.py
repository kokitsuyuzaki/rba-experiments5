#!/usr/bin/env python3
"""Build the resampling unit for one dataset: Rfam family, else a singleton.

Sequences with no Rfam hit at the gathering threshold each become their own
cluster.  They are never pooled into one "unknown" cluster, because that would
assert a relatedness the data do not support, and pooling them would also make
the interval narrower by pretending one big group behaves like one draw.
"""
from __future__ import annotations

import argparse
import csv
import pathlib


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rfam", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--level", choices=["family", "clan"], default="family")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.rfam), delimiter="\t"))
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n_unknown = 0
    with out.open("w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["dataset", "rna_id", "cluster_id", "level", "rfam_acc", "clan_acc"])
        for r in rows:
            key = r["clan_acc"] if args.level == "clan" else r["rfam_acc"]
            if not key or key == "unknown":
                key = f"singleton:{r['rna_id']}"
                n_unknown += 1
            w.writerow([r["dataset"], r["rna_id"], key, args.level, r["rfam_acc"], r["clan_acc"]])
    distinct = len({(r["clan_acc"] if args.level == "clan" else r["rfam_acc"]) for r in rows} - {"unknown", ""})
    print(f"{out}: {len(rows)} sequences, {distinct} named {args.level} groups, "
          f"{n_unknown} unassigned kept as singletons")


if __name__ == "__main__":
    main()
