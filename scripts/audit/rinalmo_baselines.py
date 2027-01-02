#!/usr/bin/env python
"""1-NN structure transfer on RiNALMo's nine ArchiveII family splits.

Round 5 §4.  The held-out family protocol is the hardest case for a
retrieval baseline that exists in this audit: every test RNA's family has
been removed from the training set wholesale, so the nearest training
sequence is in a different family by construction.  If copying a neighbour
still worked here it would be remarkable.  The expectation is that it will
not, and that is a result worth having --- it marks the condition under
which the baseline has nothing to say and a model's generalisation claim is
doing real work.

Scored under RiNALMo's own rule, which tolerates a pairing displaced by one
position in either direction, and under the strict rule used elsewhere in
this audit, so the effect of the metric is separable from the effect of the
split.  The template pool is the ``train`` partition alone (see
``rba5.rinalmo``).

Usage::

    python scripts/audit/rinalmo_baselines.py --jobs 20
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from rba5 import rinalmo, stats  # noqa: E402
from rba5.nn_baseline import build_templates  # noqa: E402
from rba5.nnsearch import mask_query, search_one  # noqa: E402
from rba5.transfer import transfer_pairs  # noqa: E402

OUT = ROOT / "results" / "tables" / "rinalmo"
PRED = ROOT / "results" / "predictions" / "rinalmo"

_POOL: dict = {}


def _init(train: dict) -> None:
    templates, objects, exact = build_templates(
        {k: v["sequence"] for k, v in train.items()},
        {k: v["pairs"] for k, v in train.items()})
    _POOL.update(templates=templates, objects=objects, exact=exact, train=train)


def _work(item):
    rid, rec = item
    seq, ref, L = rec["sequence"], set(rec["pairs"]), rec["length"]
    rows = []
    hits = search_one(mask_query(seq), _POOL["templates"], top_k=1,
                      query_masked=True)
    for method, filtered in (("B1", False), ("B1f", True)):
        if not hits:
            rows.append({"rna_id": rid, "method": method, "abstained": 1})
            continue
        h = hits[0]
        pred, _ = transfer_pairs(seq, _POOL["objects"][h.template_id],
                                 complementarity_filter=filtered)
        p_rel, r_rel, f_rel = rinalmo.ss_f1(sorted(pred), sorted(ref), L)
        p_str, r_str, f_str = rinalmo.ss_f1(sorted(pred), sorted(ref), L,
                                            allow_flexible_pairings=False)
        rows.append({"rna_id": rid, "method": method, "abstained": 0,
                     "f1_rinalmo": f_rel, "precision_rinalmo": p_rel,
                     "recall_rinalmo": r_rel, "f1_strict_pairs": f_str,
                     "nn_template": h.template_id, "nn_identity": h.identity,
                     "nn_template_family": _POOL["train"][h.template_id]["family"]})

    tid = _POOL["exact"].get(seq)
    if tid is None:
        rows.append({"rna_id": rid, "method": "B_exact", "abstained": 1})
    else:
        pairs = _POOL["train"][tid]["pairs"]
        p, r, f = rinalmo.ss_f1(sorted(pairs), sorted(ref), L)
        _p, _r, fs = rinalmo.ss_f1(sorted(pairs), sorted(ref), L,
                                   allow_flexible_pairings=False)
        rows.append({"rna_id": rid, "method": "B_exact", "abstained": 0,
                     "f1_rinalmo": f, "precision_rinalmo": p, "recall_rinalmo": r,
                     "f1_strict_pairs": fs, "nn_template": tid,
                     "nn_identity": 1.0,
                     "nn_template_family": _POOL["train"][tid]["family"]})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", nargs="*", default=list(rinalmo.FAMILIES))
    ap.add_argument("--jobs", type=int, default=16)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    PRED.mkdir(parents=True, exist_ok=True)

    summary = []
    for fam in args.families:
        train = rinalmo.load_partition(fam, "train")
        test = rinalmo.load_partition(fam, "test")
        if not test:
            print(f"{fam}: no test partition, skipping")
            continue
        t0 = time.time()
        print(f"{fam}: {len(test)} test x {len(train)} train", flush=True)
        rows = []
        with mp.Pool(args.jobs, initializer=_init, initargs=(train,)) as pool:
            for out in pool.imap_unordered(_work, sorted(test.items()),
                                           chunksize=4):
                rows.extend(out)
        d = pd.DataFrame(rows)
        d["family"] = fam
        d.to_csv(PRED / f"famfold_{fam}.tsv.gz", sep="\t", index=False)

        for method, g in d.groupby("method"):
            ans = g[g.abstained == 0]
            summary.append({
                "family": fam, "method": method, "n_test": len(test),
                "n_answered": len(ans),
                "coverage": round(len(ans) / len(test), 6),
                "mean_f1_rinalmo": (round(float(ans.f1_rinalmo.mean()), 9)
                                    if len(ans) else ""),
                "median_f1_rinalmo": (round(float(ans.f1_rinalmo.median()), 9)
                                      if len(ans) else ""),
                "mean_f1_strict_pairs": (round(float(ans.f1_strict_pairs.mean()), 9)
                                         if len(ans) else ""),
                "mean_nn_identity": (round(float(ans.nn_identity.mean()), 6)
                                     if len(ans) else ""),
            })
        b1f = d[(d.method == "B1f") & (d.abstained == 0)]
        print(f"  B1f mean {b1f.f1_rinalmo.mean():.6f} (RiNALMo rule) / "
              f"{b1f.f1_strict_pairs.mean():.6f} (strict), "
              f"mean identity {b1f.nn_identity.mean():.4f}, "
              f"{time.time() - t0:.0f}s", flush=True)

    s = pd.DataFrame(summary)
    s.to_csv(OUT / "baselines_famfold.tsv", sep="\t", index=False)

    # Pooled over the nine families, which is how the paper's headline
    # ArchiveII number is formed.
    all_rows = pd.concat([pd.read_csv(PRED / f"famfold_{f}.tsv.gz", sep="\t")
                          for f in args.families
                          if (PRED / f"famfold_{f}.tsv.gz").exists()])
    print("\npooled over families:")
    for method, g in all_rows.groupby("method"):
        ans = g[g.abstained == 0]
        print(f"  {method:8s} n={len(ans):6d} coverage={len(ans)/len(g):.3f} "
              f"RiNALMo-rule mean {ans.f1_rinalmo.mean():.6f} "
              f"strict {ans.f1_strict_pairs.mean():.6f}")
    print(f"wrote {(OUT / 'baselines_famfold.tsv').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
