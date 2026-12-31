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
  F4  one training RNA drawn at random from the family     (diagnostic, repeated)
  F5  the LEAST similar training RNA of the family         (diagnostic)

F1, F4 and F5 consume family labels and so are not single-sequence methods;
they are here to decompose where the information lives, never to be ranked
against a predictor that is given only a sequence.  F2 and F3 are legitimate
predictors: they use no label the method would not have.

The question F4 and F5 answer is the sharp one: if copying the structure of
*any* same-family RNA, however distant, already works, then the benchmark is
testing family recognition rather than folding.

Every condition is scored with the same rule and over the same test RNAs, so
the differences are attributable to the candidate pool alone.  One alignment
pass over the full training set serves all conditions: identities are computed
once and the restrictions are applied to the result.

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
import pathlib
import random
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from rba5 import datasets as ds  # noqa: E402
from rba5 import nnsearch, scoring, transfer  # noqa: E402

N_RANDOM_DRAWS = 5  # F4 is a draw, so it is repeated and averaged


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


def _identities(args):
    """All identities of one query against the whole training set."""
    qid, qseq, templates = args
    hits = nnsearch.search_one(qseq, templates, top_k=len(templates))
    return qid, [(h.template_id, h.identity, h.score, h.template_length) for h in hits]


def pick(cands, *, worst=False):
    """Best (or worst) candidate under the project's fixed tie-break."""
    if not cands:
        return None
    return (min if worst else max)(cands, key=lambda c: (c[1], c[2], -abs(c[3])))[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--test-rfam", required=True)
    ap.add_argument("--train-rfam", required=True)
    ap.add_argument("--out", required=True)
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

    # Candidate pools by family and clan, built once.
    fam_members: dict[str, list[str]] = {}
    clan_members: dict[str, list[str]] = {}
    for k, (f, c) in train_fam.items():
        if f != "unknown":
            fam_members.setdefault(f, []).append(k)
        if c != "unknown":
            clan_members.setdefault(c, []).append(k)

    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        jobs = [(i, test[i].seq, templates) for i in ids]
        for n, (qid, cands) in enumerate(ex.map(_identities, jobs, chunksize=1), 1):
            fam, clan = test_fam.get(qid, ("unknown", "unknown"))
            ref = set(map(tuple, test[qid].pairs))
            in_fam = set(fam_members.get(fam, []))
            in_clan = set(clan_members.get(clan, []))

            pools = {
                "F0_all": cands,
                "F1_family_only": [c for c in cands if c[0] in in_fam],
                "F2_family_excluded": [c for c in cands if c[0] not in in_fam],
                "F3_family_clan_excluded": [c for c in cands if c[0] not in in_fam | in_clan],
            }
            out = {
                "rna_id": qid, "length": test[qid].length, "rfam_acc": fam, "clan_acc": clan,
                "family_in_train": bool(in_fam), "n_family_in_train": len(in_fam),
                "n_ref_pairs": len(ref),
            }
            for name, pool in pools.items():
                tid = pick(pool)
                if tid is None:
                    out[f"f_{name}"] = ""
                    out[f"id_{name}"] = ""
                    out[f"tmpl_{name}"] = ""
                    continue
                pred, _ = transfer.transfer_pairs(test[qid].seq, train[tid])
                out[f"f_{name}"] = round(f1_of(pred, ref), 6)
                out[f"n_pred_{name}"] = len(pred)
                out[f"id_{name}"] = round(dict((c[0], c[1]) for c in cands)[tid], 6)
                out[f"tmpl_{name}"] = tid
            # F5: the most distant same-family training RNA.
            tid = pick(pools["F1_family_only"], worst=True)
            if tid is not None:
                pred, _ = transfer.transfer_pairs(test[qid].seq, train[tid])
                out["f_F5_family_farthest"] = round(f1_of(pred, ref), 6)
                out["id_F5_family_farthest"] = round(dict((c[0], c[1]) for c in cands)[tid], 6)
            else:
                out["f_F5_family_farthest"] = ""
                out["id_F5_family_farthest"] = ""
            # F4: a random same-family training RNA, averaged over draws.
            if in_fam:
                rng = random.Random(f"F4|{qid}")
                fs, idn = [], []
                members = sorted(in_fam)
                idmap = dict((c[0], c[1]) for c in cands)
                for _ in range(N_RANDOM_DRAWS):
                    t = rng.choice(members)
                    pred, _ = transfer.transfer_pairs(test[qid].seq, train[t])
                    fs.append(f1_of(pred, ref))
                    idn.append(idmap.get(t, float("nan")))
                out["f_F4_family_random"] = round(sum(fs) / len(fs), 6)
                out["id_F4_family_random"] = round(sum(idn) / len(idn), 6)
            else:
                out["f_F4_family_random"] = ""
                out["id_F4_family_random"] = ""
            # Did unrestricted retrieval land in the right family?
            best_all = pick(cands)
            out["retrieved_same_family"] = bool(best_all and best_all in in_fam)
            rows.append(out)
            if n % 100 == 0:
                print(f"  {n}/{len(ids)}", flush=True)

    outp = pathlib.Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    with outp.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {outp} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
