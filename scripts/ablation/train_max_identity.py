#!/usr/bin/env python
"""Maximum identity from each *training* RNA to the test set, per fold.

Why this exists
---------------
Amendment A-20.  The removal arm D was specified as

    remove(t)  iff  max over test q of identity(t, q) >= threshold

and implemented as "the training RNAs that some test RNA names as its nearest
neighbour above the threshold".  Those are not the same set.  The 1-NN table
holds one template per test RNA --- the winner --- so a training RNA that is
highly similar to a test RNA, but not that RNA's single best match, was never
a candidate for removal.  On fold 0 the arm removed 477 RNAs and left 112
behind whose sequence occurs verbatim in the test set.

The quantity in the specification is a property of the *training* RNA, so it
has to be computed in that direction: every training RNA against every test
RNA, keeping the maximum.  That is what this does, by running the project's
own exhaustive search with the roles swapped --- the training RNA is the
query, the test set is the template pool --- so the identity here is the same
number, computed by the same code, as the identity everywhere else.

Output, one row per (fold, training RNA):

    fold  train_id  max_identity  best_test_id  n_test_at_or_above_0.80

Usage::

    python scripts/ablation/train_max_identity.py --jobs 26
    python scripts/ablation/train_max_identity.py --setting sincfold_ArchiveII_seqwise
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from rba5 import rnallm  # noqa: E402
from rba5.nnsearch import mask_query, prepare_templates, search_one  # noqa: E402

OUT = ROOT / "results" / "tables" / "neighbours"

_TEMPLATES: list[tuple[str, str]] = []


def _init(templates):
    global _TEMPLATES
    _TEMPLATES = templates


def _work(item):
    train_id, seq = item
    # top_k covers the ties we report; the maximum itself needs only the best.
    hits = search_one(mask_query(seq), _TEMPLATES, top_k=1, query_masked=True)
    if not hits:
        return {"train_id": train_id, "max_identity": float("nan"),
                "best_test_id": "", "length": len(seq)}
    h = hits[0]
    return {"train_id": train_id, "max_identity": round(h.identity, 9),
            "best_test_id": h.template_id, "length": len(seq)}


def run_fold(setting: str, fold, jobs: int, force: bool) -> None:
    tag = f"{setting}" + ("" if fold is None else f"_{fold}")
    path = OUT / f"train_max_identity_{tag}.tsv.gz"
    if path.exists() and not force:
        print(f"  {tag}: already done, skipping")
        return

    cfg = rnallm.SETTINGS[setting]
    ref = rnallm.load_sequences(cfg["dataset"], rnallm.setting_repo(setting))
    test_ids, train_ids = rnallm.split_ids(setting, fold)

    test = ref.loc[test_ids]
    templates = prepare_templates({i: s for i, s in zip(test.index, test.sequence)})
    items = [(i, ref.sequence.loc[i]) for i in train_ids]
    print(f"  {tag}: {len(items)} training RNAs x {len(templates)} test RNAs", flush=True)

    t0 = time.time()
    rows = []
    if jobs > 1:
        with mp.Pool(jobs, initializer=_init, initargs=(templates,)) as pool:
            for n, out in enumerate(pool.imap_unordered(_work, items, chunksize=8), 1):
                rows.append(out)
                if n % 1000 == 0:
                    el = time.time() - t0
                    print(f"    {n}/{len(items)}  {el:.0f}s  "
                          f"eta {el / n * (len(items) - n):.0f}s", flush=True)
    else:
        _init(templates)
        rows = [_work(it) for it in items]

    df = pd.DataFrame(rows)
    df.insert(0, "fold", "" if fold is None else fold)
    df.insert(0, "setting", setting)
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.gz")
    df.sort_values("train_id").to_csv(tmp, sep="\t", index=False, compression="gzip")
    tmp.replace(path)
    print(f"  {tag}: wrote {path.relative_to(ROOT)} in {time.time() - t0:.0f}s "
          f"(>=0.80: {(df.max_identity >= 0.80).sum()}, "
          f"==1.0: {(df.max_identity >= 0.999999).sum()})", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", default="ArchiveII_kfold")
    ap.add_argument("--folds", nargs="*", default=None)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 4) // 4))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    folds = args.folds
    if folds is None:
        folds = rnallm.SETTINGS[args.setting]["folds"]
    else:
        folds = [int(f) if str(f).isdigit() else f for f in folds]
    for fold in folds:
        run_fold(args.setting, fold, args.jobs, args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
