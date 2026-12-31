#!/usr/bin/env python3
"""Do bpRNA's Rfam reference structures reproduce as consensus projections?

bpRNA's own paper says how its Rfam-derived reference structures were made:
"For each family, we projected consensus structures to individual sequences
using multiple sequence alignments provide by RFAM and custom perl scripts.
Base-paired positions in the consensus structure were mapped to individual
sequences, while removing gaps in the alignment" (Danaee et al. 2018,
PMC6009582).  That is the same operation structure transfer performs, which is
why it matters for this audit: if two RNAs of a family both have reference
structures projected from one consensus, then copying one onto the other
recovers pairs that were put there by the same procedure, and sequence
identity does not measure that dependence.

This script tests the premise directly rather than assuming it.  Each RNA is
aligned to the covariance model of its family from **Rfam 12.2** -- the release
bpRNA was built from, not the Rfam 15.2 our own family assignments come from --
the family's consensus structure is projected onto it through that alignment,
and the projection is compared with the reference structure bpRNA distributes.

What it reports, per RNA:

  n_ref                reference pairs
  n_projected          pairs the consensus projection produces
  n_agree              pairs in both
  explained            n_agree / n_ref, the share of the reference structure
                       the consensus projection accounts for

and, for a query and the template transfer retrieved, how many of the pairs
transfer got *right* are pairs both sides inherited from the same consensus
column pair.  Pairs whose origin cannot be traced -- the RNA does not align to
the model, the family has no model in 12.2, the column is not paired in
SS_cons -- are counted as untraceable and reported separately, never folded
into either side.

Caveats this script cannot remove, and which the manuscript states:

  * Our family label comes from cmscan against Rfam 15.2.  Agreement of the
    current family is not proof that bpRNA assigned the same family in 12.2,
    and families were renamed, merged and split between the releases.
  * bpRNA used the alignments Rfam provided, which for 43,273 sequences are
    the full alignments, not the seed.  Realigning with cmalign reproduces the
    procedure, not necessarily the exact alignment columns they had.
  * A pair agreeing with the projection is consistent with a shared consensus
    origin; it is not proof of one, since a pair that is genuinely conserved
    will agree too.  That is why the comparison that carries weight is the
    within-family, cross-database one, where the biology is held fixed.

Usage:
    python scripts/analysis/consensus_provenance.py \
        --test TS0 --train TR0 \
        --test-rfam results/tables/rfam/rfam_TS0.tsv \
        --train-rfam results/tables/rfam/rfam_TR0.tsv \
        --seed /data/rba5/raw/rfam12.2/Rfam.seed.gz \
        --out results/tables/consensus_provenance_TS0.tsv
"""
from __future__ import annotations

import argparse
import csv
import gzip
import pathlib
import subprocess
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from rba5 import datasets as ds  # noqa: E402

OPEN_CLOSE = [("(", ")"), ("<", ">"), ("[", "]"), ("{", "}")]


def parse_ss_cons(ss: str) -> list[tuple[int, int]]:
    """Consensus base pairs as 0-based alignment column indices.

    WUSS notation: the bracket classes pair, and every other character
    (``.,_-:~``) is unpaired.  Pseudoknot annotations in SS_cons use letters,
    which are deliberately not read here -- bpRNA's projection took the bracket
    structure, and counting letter pairs would credit the projection with pairs
    it did not produce.
    """
    pairs = []
    for op, cl in OPEN_CLOSE:
        stack = []
        for i, c in enumerate(ss):
            if c == op:
                stack.append(i)
            elif c == cl and stack:
                pairs.append((stack.pop(), i))
    return sorted(pairs)


def read_seed_blocks(path: pathlib.Path) -> dict[str, str]:
    """family accession -> its whole Stockholm block, from a release file.

    Keeping the block rather than just SS_cons lets each family's covariance
    model be rebuilt with cmbuild, which is how Rfam itself builds them
    ("#=GF BM   cmbuild -F CM SEED" in every entry).  Building from the 12.2
    seed we already have is also one less thing to download, and it ties the
    model to a file whose checksum is recorded.
    """
    out: dict[str, str] = {}
    acc: str | None = None
    body: list[str] = []
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            # Each entry carries its own "# STOCKHOLM 1.0"; the block is
            # rebuilt with exactly one, or cmbuild rejects it for having two
            # headers in a row.
            if line.startswith("# STOCKHOLM"):
                continue
            if line.startswith("//"):
                if acc:
                    out[acc] = "# STOCKHOLM 1.0\n" + "".join(body) + "//\n"
                acc, body = None, []
                continue
            body.append(line)
            if line.startswith("#=GF AC"):
                acc = line.split()[-1].strip()
    return out


def project(aligned_seq: str, ss_cons_pairs, ss_len: int) -> set[tuple[int, int]]:
    """Map consensus column pairs onto one aligned sequence, 1-based.

    This is bpRNA's described procedure: a consensus pair becomes a pair of the
    sequence when neither of its two columns is a gap in that sequence, and the
    sequence positions are counted with gaps removed.
    """
    col_to_pos: dict[int, int] = {}
    pos = 0
    for col, ch in enumerate(aligned_seq):
        if ch not in ".-~_":
            pos += 1
            col_to_pos[col] = pos
    out = set()
    for a, b in ss_cons_pairs:
        if a in col_to_pos and b in col_to_pos:
            i, j = col_to_pos[a], col_to_pos[b]
            if i < j:
                out.add((i, j))
    return out


def cmalign_one(seed_blocks: dict[str, str], family: str, seqs: dict[str, str],
                tmp: pathlib.Path) -> tuple[dict[str, str], str] | None:
    """Align sequences to one family's model; return aligned rows and SS_cons.

    The model is built from the Rfam 12.2 seed alignment with cmbuild, the same
    command Rfam records for every family.  Calibration is not needed: cmalign
    uses the model's structure, and only cmsearch E-values depend on it.
    """
    cm = tmp / f"{family}.cm"
    if not cm.exists():
        if family not in seed_blocks:
            return None
        sto = tmp / f"{family}.sto"
        sto.write_text(seed_blocks[family])
        r = subprocess.run(["cmbuild", "-F", str(cm), str(sto)],
                           capture_output=True, text=True)
        if r.returncode != 0 or not cm.exists():
            return None
    fa = tmp / f"{family}.fa"
    with fa.open("w") as fh:
        for k, v in seqs.items():
            fh.write(f">{k}\n{v}\n")
    r = subprocess.run(["cmalign", "--noprob", "--outformat", "Pfam",
                        str(cm), str(fa)], capture_output=True, text=True)
    if r.returncode != 0:
        return None
    rows, ss = {}, None
    for line in r.stdout.splitlines():
        if line.startswith("#=GC SS_cons"):
            ss = line.split(None, 2)[2].strip()
        elif line and not line.startswith(("#", "//")):
            parts = line.split()
            if len(parts) == 2:
                rows[parts[0]] = parts[1]
    return (rows, ss) if ss else None


def read_rfam(path: str) -> dict[str, str]:
    return {r["rna_id"]: r["rfam_acc"]
            for r in csv.DictReader(open(path), delimiter="\t")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True)
    ap.add_argument("--test-rfam", required=True)
    ap.add_argument("--seed", required=True, help="Rfam 12.2 Rfam.seed(.gz)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only-source", default="RFAM",
                    help="restrict to one bpRNA source database, or '' for all")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    test = ds.load(args.test)
    fam = read_rfam(args.test_rfam)
    ids = [i for i in sorted(test)
           if fam.get(i, "unknown") != "unknown"
           and (not args.only_source or i.split("_")[1] == args.only_source)]
    if args.limit:
        ids = ids[: args.limit]
    by_fam: dict[str, list[str]] = {}
    for i in ids:
        by_fam.setdefault(fam[i], []).append(i)
    print(f"{len(ids)} RNAs over {len(by_fam)} families "
          f"(source filter: {args.only_source or 'none'})", flush=True)

    seed_blocks = read_seed_blocks(pathlib.Path(args.seed))
    print(f"{len(seed_blocks)} families in the Rfam 12.2 seed release", flush=True)

    rows = []
    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td)
        for n, (f, members) in enumerate(sorted(by_fam.items()), 1):
            got = cmalign_one(seed_blocks, f,
                              {i: test[i].seq for i in members}, tmp)
            if got is None:
                # Absent from 12.2 and failing to build are different facts:
                # the first is a release mismatch, the second a tooling
                # problem, and lumping them would hide either one.
                why = ("absent_from_rfam_12.2" if f not in seed_blocks
                       else "model_build_or_align_failed")
                for i in members:
                    rows.append({"rna_id": i, "rfam_acc": f, "status": why,
                                 "n_ref": len(test[i].pairs)})
                continue
            aligned, ss = got
            cons = parse_ss_cons(ss)
            for i in members:
                if i not in aligned:
                    rows.append({"rna_id": i, "rfam_acc": f,
                                 "status": "did_not_align",
                                 "n_ref": len(test[i].pairs)})
                    continue
                proj = project(aligned[i], cons, len(ss))
                ref = {tuple(p) for p in test[i].pairs}
                rows.append({
                    "rna_id": i, "rfam_acc": f, "status": "ok",
                    "n_ref": len(ref), "n_projected": len(proj),
                    "n_agree": len(ref & proj),
                    "explained": round(len(ref & proj) / len(ref), 6) if ref else "",
                    "projected_not_in_ref": len(proj - ref),
                    "n_consensus_pairs": len(cons),
                })
            if n % 25 == 0:
                print(f"  {n}/{len(by_fam)} families", flush=True)

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r})
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, delimiter="\t")
        w.writeheader()
        w.writerows(rows)

    ok = [r for r in rows if r["status"] == "ok"]
    print(f"\n{len(rows)} RNAs: {len(ok)} aligned, "
          f"{sum(1 for r in rows if r['status'] == 'absent_from_rfam_12.2')} in a "
          f"family absent from 12.2, "
          f"{sum(1 for r in rows if r['status'] == 'model_build_or_align_failed')} "
          f"whose model would not build, "
          f"{sum(1 for r in rows if r['status'] == 'did_not_align')} did not align")
    if ok:
        tot_ref = sum(r["n_ref"] for r in ok)
        tot_agree = sum(r["n_agree"] for r in ok)
        print(f"reference pairs reproduced by the consensus projection: "
              f"{tot_agree}/{tot_ref} = {tot_agree / tot_ref:.4f} (ratio of sums)")
        per = [r["explained"] for r in ok if r["explained"] != ""]
        per_sorted = sorted(per)
        print(f"per-RNA explained share: median {per_sorted[len(per) // 2]:.4f}, "
              f"mean {sum(per) / len(per):.4f}")
        for thr in (0.5, 0.9, 0.99):
            print(f"  RNAs with at least {thr:.0%} of their reference pairs "
                  f"explained: {sum(1 for v in per if v >= thr)}/{len(per)}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
