#!/usr/bin/env python3
"""Run the missing baselines (B0-B5) on one (test set, training set) pair.

Writes one row per (sequence, method) with the predicted pair set and the
score under both scoring rules, so that Phase 6 (claim audit), Phase 7
(similarity dependence) and Phase 9 (base-pair decomposition) all read from
the same per-sequence file.

The neighbour table produced by ``scripts/similarity/compute_neighbours.py``
is reused rather than recomputed, so the neighbour a baseline uses is exactly
the one the similarity analysis reports.

Usage:
    python scripts/baselines/run_baselines.py \
        --test TS0 --train TR0 \
        --neighbours results/tables/neighbours/TS0_vs_TR0.tsv.gz \
        --out results/predictions/TS0_from_TR0.tsv.gz
"""
from __future__ import annotations

import argparse
import csv
import gzip
import multiprocessing as mp
import pathlib
import random
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from rba5 import datasets as ds  # noqa: E402
from rba5.compat import score_mxfold2  # noqa: E402
from rba5.fold import length_matched_transfer, permute_labels, random_template_transfer, rnafold  # noqa: E402
from rba5.formats import RNA  # noqa: E402
from rba5.nnsearch import Hit  # noqa: E402
from rba5.scoring import count_pairs  # noqa: E402
from rba5.transfer import knn_transfer  # noqa: E402

COLUMNS = [
    "test_set", "train_set", "rna_id", "method", "length", "n_ref_pairs",
    "nn_identity", "nn_template", "n_pred_pairs",
    "tp_exact", "fp_exact", "fn_exact", "precision_exact", "recall_exact", "f1_exact",
    "tp_shift", "fp_shift", "fn_shift", "f1_shift",
    "ppv_mx", "sen_mx", "f_mx", "mcc_mx",
    "pairs",
]


def encode_pairs(pairs) -> str:
    return ",".join(f"{i}-{j}" for i, j in sorted(pairs))


def decode_pairs(text: str) -> frozenset[tuple[int, int]]:
    if not text:
        return frozenset()
    return frozenset(tuple(int(x) for x in p.split("-")) for p in text.split(","))


def read_neighbours(path: str, top_k: int = 10) -> dict[str, list[Hit]]:
    out: dict[str, list[Hit]] = {}
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            rank = int(row["rank"])
            if rank > top_k:
                continue
            out.setdefault(row["query_id"], []).append(
                Hit(
                    template_id=row["template_id"],
                    identity=float(row["identity"]),
                    identity_semiglobal=float(row["identity_semiglobal"]),
                    coverage=float(row["coverage"]),
                    score=int(row["score"]),
                    n_match=int(row["n_match"]),
                    aln_columns=int(row["aln_columns"]),
                    template_length=int(row["template_length"]),
                    rank=rank,
                )
            )
    for v in out.values():
        v.sort(key=lambda h: h.rank)
    return out


_TRAIN: dict[str, RNA] = {}
_NEIGH: dict[str, list[Hit]] = {}
_PERM: dict[str, str] = {}
_B3_THRESHOLD = 0.0


def _init(train, neigh, perm, b3) -> None:
    global _TRAIN, _NEIGH, _PERM, _B3_THRESHOLD
    _TRAIN, _NEIGH, _PERM, _B3_THRESHOLD = train, neigh, perm, b3


def _predict_all(rna: RNA) -> list[tuple[str, frozenset, float, str]]:
    """Return (method, pairs, nn_identity, template) for one test RNA."""
    nbrs = _NEIGH.get(rna.rna_id, [])
    out: list[tuple[str, frozenset, float, str]] = []

    fold_pairs, _mfe = rnafold(rna.seq)
    out.append(("B0_RNAfold", fold_pairs, float("nan"), ""))

    for label, filt in (("B1_transfer", False), ("B1f_transfer_filtered", True)):
        res = knn_transfer(rna, _TRAIN, k=1, complementarity_filter=filt, neighbours=nbrs)
        out.append((label, res.pairs, res.identity, res.templates[0] if res.templates else ""))

    for k in (3, 5, 10):
        if len(nbrs) >= k:
            res = knn_transfer(rna, _TRAIN, k=k, complementarity_filter=True, neighbours=nbrs)
            out.append((f"B2_knn{k}", res.pairs, res.identity, ";".join(res.templates)))
            resw = knn_transfer(rna, _TRAIN, k=k, complementarity_filter=True,
                                weight_by_identity=True, neighbours=nbrs)
            out.append((f"B2_knn{k}_weighted", resw.pairs, resw.identity, ";".join(resw.templates)))

    # B3: transfer above the validation-chosen threshold, fold below it.
    b1f = next(p for m, p, _i, _t in out if m == "B1f_transfer_filtered")
    ident = nbrs[0].identity if nbrs else float("nan")
    use_transfer = ident == ident and ident >= _B3_THRESHOLD
    out.append(("B3_retrieval_or_fold", b1f if use_transfer else fold_pairs, ident,
                "transfer" if use_transfer else "rnafold"))

    rng = random.Random(hash(rna.rna_id) & 0xFFFFFFFF)
    pairs, pick = random_template_transfer(rna, _TRAIN, rng=rng)
    out.append(("B5a_random_template", pairs, float("nan"), pick))
    pairs, pick = length_matched_transfer(rna, _TRAIN, rng=rng)
    out.append(("B5b_length_matched", pairs, float("nan"), pick))
    if nbrs and _PERM:
        donor_id = _PERM.get(nbrs[0].template_id)
        if donor_id:
            res = knn_transfer(rna, {donor_id: _TRAIN[donor_id]}, k=1, complementarity_filter=True)
            out.append(("B5c_shuffled_label", res.pairs, nbrs[0].identity, donor_id))
    return out


def _work(rna: RNA) -> list[list]:
    rows = []
    for method, pairs, ident, template in _predict_all(rna):
        ex = count_pairs(pairs, rna.pairs, rule="exact")
        sh = count_pairs(pairs, rna.pairs, rule="shift")
        mx = score_mxfold2(pairs, rna.pairs, rna.length)
        rows.append([
            None, None, rna.rna_id, method, rna.length, len(rna.pairs),
            f"{ident:.6f}" if ident == ident else "", template, len(pairs),
            ex.tp, ex.fp, ex.fn, f"{ex.precision:.6f}", f"{ex.recall:.6f}", f"{ex.f1:.6f}",
            sh.tp, sh.fp, sh.fn, f"{sh.f1:.6f}",
            f"{mx['ppv']:.6f}", f"{mx['sen']:.6f}", f"{mx['f']:.6f}", f"{mx['mcc']:.6f}",
            encode_pairs(pairs),
        ])
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--neighbours", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--b3-threshold", type=float, required=True,
                    help="identity cutoff for B3, chosen on a validation set only")
    ap.add_argument("--processes", type=int, default=32)
    ap.add_argument("--control-seed", type=int, default=20261231)
    args = ap.parse_args()

    test = ds.load(args.test)
    train = ds.load(args.train)
    neigh = read_neighbours(args.neighbours)
    missing = [k for k in test if k not in neigh]
    if missing:
        raise SystemExit(f"{len(missing)} test RNAs have no neighbour row, e.g. {missing[:3]}")

    perm = permute_labels(sorted(train), rng=random.Random(args.control_seed))

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with gzip.open(out_path, "wt") as fh:
        fh.write("\t".join(COLUMNS) + "\n")
        with mp.Pool(args.processes, initializer=_init,
                     initargs=(train, neigh, perm, args.b3_threshold)) as pool:
            for i, rows in enumerate(pool.imap(_work, [test[k] for k in sorted(test)], chunksize=4), 1):
                for r in rows:
                    r[0], r[1] = args.test, args.train
                    fh.write("\t".join(str(x) for x in r) + "\n")
                if i % 200 == 0:
                    print(f"  {i}/{len(test)} ({time.time() - t0:.0f}s)", file=sys.stderr, flush=True)
    print(f"wrote {out_path} in {time.time() - t0:.0f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
