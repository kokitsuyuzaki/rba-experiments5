#!/usr/bin/env python3
"""Which base pairs does a model get that structure transfer cannot? (Phase 9)

For each test RNA, with G the reference pairs, N the pairs predicted by 1-NN
structure transfer and M the pairs predicted by the audited model:

  Recovery rate       |(G \\ N) & M| / |G \\ N|
      of the reference pairs transfer misses, the share the model recovers
  Retention rate      |G & N & M| / |G & N|
      of the reference pairs transfer already gets, the share the model keeps
  Novel-pair precision |(M \\ N) & G| / |M \\ N|
      of the pairs the model adds beyond transfer, the share that are right

Denominators of zero give NA, never 0, so a sequence where transfer was already
perfect does not count as a recovery failure.

Pairs are also stratified by span (short-range < 12 nt vs long-range),
canonicity, whether they are pseudoknotted in the reference, and whether the
transferred template supported them, which separates "the model knew the
family" from "the model folded the sequence".

Usage:
    python scripts/analysis/pair_decomposition.py \
        --predictions results/predictions/TS0_from_TR0.tsv.gz \
        --model-name MXfold2 --model-bpseq-dir /data/rba5/rerun/mxfold2_TR0/TS0_bpseq \
        --test TS0 --transfer-method B1f_transfer_filtered \
        --out results/plot_data/pair_decomposition_TS0_MXfold2.tsv
"""
from __future__ import annotations

import argparse
import csv
import gzip
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from rba5 import datasets as ds  # noqa: E402
from rba5.formats import CANONICAL, pseudoknotted_pairs, read_bpseq  # noqa: E402

SHORT_RANGE = 12


def _ratio(num: int, den: int) -> str:
    return f"{num / den:.6f}" if den else ""


def load_model_pairs(directory: pathlib.Path) -> dict[str, frozenset[tuple[int, int]]]:
    out = {}
    for p in sorted(directory.glob("*.bpseq")):
        out[p.stem] = read_bpseq(p).pairs
    return out


def load_transfer_pairs(path: str, test_set: str, method: str) -> dict[str, frozenset[tuple[int, int]]]:
    out = {}
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if row["test_set"] != test_set or row["method"] != method:
                continue
            txt = row["pairs"]
            out[row["rna_id"]] = frozenset(
                tuple(int(x) for x in p.split("-")) for p in txt.split(",")
            ) if txt else frozenset()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--model-bpseq-dir", required=True)
    ap.add_argument("--transfer-method", default="B1f_transfer_filtered")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    data = ds.load(args.test)
    model = load_model_pairs(pathlib.Path(args.model_bpseq_dir))
    transfer = load_transfer_pairs(args.predictions, args.test, args.transfer_method)
    missing = sorted(set(data) - set(model))
    if missing:
        print(f"warning: {len(missing)} RNAs without a {args.model_name} prediction, "
              f"e.g. {missing[:3]}", file=sys.stderr)

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "test_set", "model", "transfer_method", "rna_id", "length", "nn_identity",
        "n_ref", "n_transfer", "n_model",
        "both_right", "model_only_right", "transfer_only_right",
        "shared_error", "model_novel_error", "transfer_error_avoided",
        "recovery_rate", "retention_rate", "novel_pair_precision", "error_avoidance_rate",
        "ref_missed_by_transfer", "ref_hit_by_transfer", "model_beyond_transfer",
        "recovered_short_range", "recovered_long_range",
        "recovered_canonical", "recovered_noncanonical", "recovered_pseudoknotted",
        "missed_by_transfer_short", "missed_by_transfer_long",
        "missed_by_transfer_canonical", "missed_by_transfer_noncanonical",
        "missed_by_transfer_pseudoknotted",
    ]

    # identity per RNA, from the prediction file
    ident: dict[str, str] = {}
    opener = gzip.open if args.predictions.endswith(".gz") else open
    with opener(args.predictions, "rt") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if row["test_set"] == args.test and row["method"] == args.transfer_method:
                ident[row["rna_id"]] = row["nn_identity"]

    with out.open("w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(cols)
        for rid in sorted(data):
            if rid not in model or rid not in transfer:
                continue
            rna = data[rid]
            G, N, M = rna.pairs, transfer[rid], model[rid]
            pk = pseudoknotted_pairs(G)

            both = G & N & M
            model_only = (G - N) & M
            transfer_only = (G & N) - M
            shared_err = (N & M) - G
            model_novel_err = M - (G | N)
            transfer_err = N - G
            transfer_err_avoided = transfer_err - M

            g_minus_n = G - N
            g_and_n = G & N
            m_minus_n = M - N

            def split(pairs):
                short = sum(1 for i, j in pairs if j - i < SHORT_RANGE)
                canon = sum(1 for i, j in pairs if (rna.seq[i - 1] + rna.seq[j - 1]) in CANONICAL)
                knot = sum(1 for p in pairs if p in pk)
                return short, len(pairs) - short, canon, len(pairs) - canon, knot

            r_short, r_long, r_can, r_non, r_pk = split(model_only)
            m_short, m_long, m_can, m_non, m_pk = split(g_minus_n)

            w.writerow([
                args.test, args.model_name, args.transfer_method, rid, rna.length,
                ident.get(rid, ""),
                len(G), len(N), len(M),
                len(both), len(model_only), len(transfer_only),
                len(shared_err), len(model_novel_err), len(transfer_err_avoided),
                _ratio(len(model_only), len(g_minus_n)),
                _ratio(len(both), len(g_and_n)),
                _ratio(len(m_minus_n & G), len(m_minus_n)),
                _ratio(len(transfer_err_avoided), len(transfer_err)),
                len(g_minus_n), len(g_and_n), len(m_minus_n),
                r_short, r_long, r_can, r_non, r_pk,
                m_short, m_long, m_can, m_non, m_pk,
            ])
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
