#!/usr/bin/env python3
"""Assign an Rfam family and clan to every RNA of a dataset (Phase 4, L4/L5).

Rfam membership is not distributed with these benchmarks, so it is recomputed
once, against a fixed release, with Infernal's ``cmscan``.  The release is
pinned in ``config/versions.yaml``; changing it changes every family-wise
number downstream, so it is recorded with its checksums rather than taken from
whatever "CURRENT" points at.

Rules from the analysis plan: a sequence with no hit at or above the family's
gathering threshold is ``unknown``; two ``unknown`` sequences are never placed
in the same clan, and ``unknown`` is not treated as proof of independence
either.  Clan filtering (``--clanin``) lets overlapping families compete, so
one sequence gets one family.

Usage:
    python scripts/annotation/assign_rfam.py --dataset TS0 \
        --out results/tables/rfam_TS0.tsv --threads 32
"""
from __future__ import annotations

import argparse
import csv
import gzip
import os
import pathlib
import subprocess
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from rba5 import datasets as ds  # noqa: E402
from rba5.formats import write_fasta  # noqa: E402

DATA_ROOT = pathlib.Path(os.environ.get("RBA5_DATA_ROOT", "/data/rba5"))
RFAM_DIR = DATA_ROOT / "raw" / "rfam15.2"


def ensure_pressed(cm: pathlib.Path) -> pathlib.Path:
    """cmpress the covariance model library once."""
    plain = cm.with_suffix("") if cm.suffix == ".gz" else cm
    if cm.suffix == ".gz" and not plain.exists():
        with gzip.open(cm, "rb") as src, plain.open("wb") as dst:
            while chunk := src.read(1 << 22):
                dst.write(chunk)
    if not plain.with_suffix(plain.suffix + ".i1m").exists():
        subprocess.run(["cmpress", str(plain)], check=True, capture_output=True)
    return plain


def load_clans() -> dict[str, str]:
    """accession -> clan accession, from Rfam's clan_membership table."""
    out: dict[str, str] = {}
    path = RFAM_DIR / "clan_membership.txt.gz"
    if not path.exists():
        return out
    with gzip.open(path, "rt") as fh:
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if len(f) >= 2:
                out[f[1]] = f[0]
    return out


def load_family_names() -> dict[str, str]:
    out: dict[str, str] = {}
    path = RFAM_DIR / "family.txt.gz"
    if not path.exists():
        return out
    with gzip.open(path, "rt", errors="replace") as fh:
        for line in fh:
            f = line.split("\t")
            if len(f) >= 2:
                out[f[0]] = f[1]
    return out


def run_cmscan(fasta: pathlib.Path, cm: pathlib.Path, tblout: pathlib.Path, threads: int,
               clanin: pathlib.Path | None) -> None:
    cmd = ["cmscan", "--cut_ga", "--rfam", "--nohmmonly", "--noali",
           "--cpu", str(threads), "--tblout", str(tblout)]
    if clanin and clanin.exists():
        cmd += ["--clanin", str(clanin), "--fmt", "2"]
    cmd += [str(cm), str(fasta)]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)


def parse_tblout(path: pathlib.Path, fmt2: bool) -> dict[str, tuple[str, float, str]]:
    """query -> (accession, bitscore, olp) keeping the best scoring non-overlapping hit."""
    best: dict[str, tuple[str, float, str]] = {}
    for line in path.read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        f = line.split()
        if fmt2:
            # idx target accession query accession clan mdl mdl_from .. score .. olp ..
            acc, query, score, olp = f[2], f[3], float(f[16]), f[19]
            if olp == "=":  # a hit marked as contained in a better one
                continue
        else:
            acc, query, score, olp = f[1], f[2], float(f[14]), "-"
        prev = best.get(query)
        if prev is None or score > prev[1]:
            best[query] = (acc, score, olp)
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--cm", default=str(RFAM_DIR / "Rfam.cm.gz"))
    ap.add_argument("--clanin", default=str(RFAM_DIR / "Rfam.clanin"))
    ap.add_argument("--keep-tblout", default="")
    args = ap.parse_args()

    data = ds.load(args.dataset)
    cm = ensure_pressed(pathlib.Path(args.cm))
    clans, names = load_clans(), load_family_names()

    tmp = pathlib.Path(tempfile.mkdtemp(prefix="rba5_cmscan_"))
    fasta = tmp / f"{args.dataset}.fasta"
    write_fasta(((k, data[k].seq) for k in sorted(data)), fasta)
    tblout = pathlib.Path(args.keep_tblout) if args.keep_tblout else tmp / f"{args.dataset}.tblout"
    tblout.parent.mkdir(parents=True, exist_ok=True)
    clanin = pathlib.Path(args.clanin)
    print(f"cmscan: {len(data)} sequences of {args.dataset} against {cm.name}", file=sys.stderr)
    run_cmscan(fasta, cm, tblout, args.threads, clanin)
    best = parse_tblout(tblout, fmt2=clanin.exists())

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n_hit = 0
    with out.open("w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["dataset", "rna_id", "rfam_acc", "rfam_id", "clan_acc", "bitscore", "rfam_release"])
        for k in sorted(data):
            hit = best.get(k)
            if hit:
                n_hit += 1
                acc, score, _olp = hit
                w.writerow([args.dataset, k, acc, names.get(acc, ""), clans.get(acc, "unknown"),
                            f"{score:.1f}", "15.2"])
            else:
                w.writerow([args.dataset, k, "unknown", "", "unknown", "", "15.2"])
    print(f"{args.dataset}: {n_hit}/{len(data)} assigned a family at the gathering threshold")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
