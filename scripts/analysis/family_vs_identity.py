#!/usr/bin/env python3
"""Separate what family membership contributes from what retrieval contributes.

Structure transfer does two things at once: it finds a training RNA of the
same family, and among those it finds the most similar one.  The audit so far
cannot tell which of the two is doing the work.  This script takes them apart
by restricting the candidate pool and rerunning the same transfer:

  F0  retrieve from the whole training set                (the baseline as used)
  F1  retrieve only within the test RNA's own family       (diagnostic)
  F2  retrieve with that family excluded
  F3  retrieve with the family and its clan excluded
  F4  one training RNA drawn at random from the family     (diagnostic)
  F5  the LEAST similar training RNA of the family         (diagnostic)
  F6  the median-similarity training RNA of the family     (diagnostic)

F1 and F4-F6 consume family labels and so are not single-sequence methods;
they are here to decompose where the information lives, never to be ranked
against a predictor that is given only a sequence.  F2 and F3 are legitimate
predictors: they use no label the method would not have.

The question F4-F6 answer is the sharp one: if copying the structure of *any*
same-family RNA, however distant, already works, then the benchmark is testing
family recognition rather than folding.

F4 is computed **exactly**, not sampled.  Every same-family candidate is
transferred and scored (135,492 transfers on TS0 x TR0), so the expected F1 of
drawing a family member uniformly at random is the mean of the full set and
carries no Monte Carlo error at all; the median and the nearest/farthest
members come out of the same pass.  The per-candidate scores are written out
as well, which is what makes the within-family identity-to-F1 relation and the
candidate-count stratification computable downstream.

One alignment pass over the full training set serves every condition:
identities are computed once and the restrictions are applied to the result.

Usage:
    python scripts/analysis/family_vs_identity.py \
        --test TS0 --train TR0 \
        --test-rfam results/tables/rfam/rfam_TS0.tsv \
        --train-rfam results/tables/rfam/rfam_TR0.tsv \
        --out results/plot_data/family_vs_identity_TS0.tsv
"""
from __future__ import annotations

import argparse
import csv
import gzip
import pathlib
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from rba5 import datasets as ds  # noqa: E402
from rba5 import nnsearch, scoring, transfer  # noqa: E402

_W: dict = {}


def _init(train, templates, fam_members, clan_members, test_fam):
    _W.update(train=train, templates=templates, fam_members=fam_members,
              clan_members=clan_members, test_fam=test_fam)


def f1_of(pred, ref) -> float:
    """F1 under the project's convention: an undefined score counts as 0.

    scoring.score returns NaN when nothing is predicted, which is the honest
    arithmetic.  Every published scorer this project reproduces -- MXfold2's
    and UFold's alike -- charges that case as 0 instead, and the stored
    baselines follow suit, so the same convention is applied here or the
    numbers would not be comparable.  Whether a prediction was empty is
    recorded separately rather than being left to be inferred from a zero.
    """
    f = scoring.score(pred, ref)["f1"]
    return 0.0 if f != f else f


def read_rfam(path: str) -> dict[str, tuple[str, str]]:
    return {
        r["rna_id"]: (r["rfam_acc"], r["clan_acc"])
        for r in csv.DictReader(open(path), delimiter="\t")
    }


def _one(job):
    """Everything for one test RNA, in a worker process."""
    qid, qseq, qpairs = job
    train = _W["train"]
    cands = [(h.template_id, h.identity, h.score, h.template_length)
             for h in nnsearch.search_one(qseq, _W["templates"],
                                          top_k=len(_W["templates"]))]
    qlen = len(qseq)
    ref = set(map(tuple, qpairs))
    fam, clan = _W["test_fam"].get(qid, ("unknown", "unknown"))
    in_fam = set(_W["fam_members"].get(fam, []))
    in_clan = set(_W["clan_members"].get(clan, []))
    idmap = {c[0]: c[1] for c in cands}

    def transfer_f1(tid):
        pred, _ = transfer.transfer_pairs(qseq, train[tid])
        return f1_of(pred, ref), len(pred)

    pools = {
        "F0_all": cands,
        "F1_family_only": [c for c in cands if c[0] in in_fam],
        "F2_family_excluded": [c for c in cands if c[0] not in in_fam],
        "F3_family_clan_excluded": [c for c in cands if c[0] not in in_fam | in_clan],
    }
    out = {
        "rna_id": qid, "length": qlen, "rfam_acc": fam, "clan_acc": clan,
        "family_in_train": bool(in_fam), "n_family_in_train": len(in_fam),
        "n_ref_pairs": len(ref),
    }
    for name, pool in pools.items():
        tid = nnsearch.pick(pool, qlen)
        if tid is None:
            out[f"f_{name}"] = out[f"id_{name}"] = out[f"tmpl_{name}"] = ""
            continue
        f, npred = transfer_f1(tid)
        out[f"f_{name}"] = round(f, 6)
        out[f"n_pred_{name}"] = npred
        out[f"id_{name}"] = round(idmap[tid], 6)
        out[f"tmpl_{name}"] = tid

    # The exhaustive within-family pass: every member scored once.
    members = pools["F1_family_only"]
    per_cand = []
    if members:
        for c in members:
            f, npred = transfer_f1(c[0])
            per_cand.append((qid, c[0], round(c[1], 6), c[3], round(f, 6), npred))
        fs = [p[4] for p in per_cand]
        out["f_F4_family_random_exact"] = round(statistics.fmean(fs), 6)
        out["f_F4_sd"] = round(statistics.stdev(fs), 6) if len(fs) > 1 else 0.0
        out["id_F4_family_random"] = round(statistics.fmean([p[2] for p in per_cand]), 6)
        # F5 / F6 by the project's distance rule, not by their F1.
        far = nnsearch.pick(members, qlen, worst=True)
        out["f_F5_family_farthest"] = round(dict((p[1], p[4]) for p in per_cand)[far], 6)
        out["id_F5_family_farthest"] = round(idmap[far], 6)
        ordered = sorted(members, key=lambda c: nnsearch.rank_key(c, qlen))
        med = ordered[len(ordered) // 2][0]
        out["f_F6_family_median"] = round(dict((p[1], p[4]) for p in per_cand)[med], 6)
        out["id_F6_family_median"] = round(idmap[med], 6)
        out["f_family_best_possible"] = round(max(fs), 6)
    else:
        for k in ("f_F4_family_random_exact", "f_F4_sd", "id_F4_family_random",
                  "f_F5_family_farthest", "id_F5_family_farthest",
                  "f_F6_family_median", "id_F6_family_median",
                  "f_family_best_possible"):
            out[k] = ""

    best_all = nnsearch.pick(cands, qlen)
    out["retrieved_same_family"] = bool(best_all and best_all in in_fam)
    out["max_identity_in_family"] = round(max((c[1] for c in members), default=float("nan")), 6) if members else ""
    outside = [c[1] for c in pools["F2_family_excluded"]]
    out["max_identity_outside_family"] = round(max(outside), 6) if outside else ""
    return out, per_cand


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--test-rfam", required=True)
    ap.add_argument("--train-rfam", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-candidate", default="", help="optional TSV.gz of every within-family transfer")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="first N test RNAs, for a smoke run")
    args = ap.parse_args()

    test = ds.load(args.test)
    train = ds.load(args.train)
    test_fam = read_rfam(args.test_rfam)
    train_fam = read_rfam(args.train_rfam)

    ids = sorted(test)[: args.limit] if args.limit else sorted(test)
    templates = nnsearch.prepare_templates({k: v.seq for k, v in train.items()})
    print(f"{len(ids)} test RNAs against {len(templates)} training RNAs", flush=True)

    fam_members: dict[str, list[str]] = {}
    clan_members: dict[str, list[str]] = {}
    for k, (f, c) in train_fam.items():
        if f != "unknown":
            fam_members.setdefault(f, []).append(k)
        if c != "unknown":
            clan_members.setdefault(c, []).append(k)

    rows, per_cand_all = [], []
    jobs = [(i, test[i].seq, test[i].pairs) for i in ids]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init,
                             initargs=(train, templates, fam_members,
                                       clan_members, test_fam)) as ex:
        for n, (out, pc) in enumerate(ex.map(_one, jobs, chunksize=1), 1):
            rows.append(out)
            per_cand_all.extend(pc)
            if n % 100 == 0:
                print(f"  {n}/{len(ids)}", flush=True)

    outp = pathlib.Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r})
    with outp.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {outp}  ({len(rows)} rows)")

    if args.per_candidate:
        p = pathlib.Path(args.per_candidate)
        p.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(p, "wt", newline="") as fh:
            w = csv.writer(fh, delimiter="\t")
            w.writerow(["rna_id", "template_id", "identity", "template_length", "f1", "n_pred"])
            w.writerows(per_cand_all)
        print(f"wrote {p}  ({len(per_cand_all)} within-family transfers)")


if __name__ == "__main__":
    main()
