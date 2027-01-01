#!/usr/bin/env python
"""Tier B audit of TU-Fold (round 5 §4).

TU-Fold publishes its RNA8F dataset, its three trained models and its
prediction script, so the evaluation condition can be rebuilt exactly rather
than read off a table: we run their weights on their test partitions with
their own code, and score with their own metric.

What is fixed before anything is run
------------------------------------
``model_weights/run_k/config.json`` names
``.../processing_k/final_np_dataset_by_seq_len_train_valid_test`` as its
dataset root, which pairs run ``k`` with ``dataset_fold_k``; the pairing is
not guessed from the scores.  The same config lists
``sub_dataset_list = ["150", "500"]``, so each model trains on the union of
both length caps, and the template pool for the baseline is that union.
``exp_main.py`` fits on ``train`` and uses ``valid`` only to keep the best
checkpoint, so the supervised training set is ``train`` --- the same
distinction that A-21 had to repair for sincFold, applied here before the
first run rather than after.

Outputs
-------
``results/tables/tufold/per_sequence.tsv``    every method, every test RNA
``results/tables/tufold/summary.tsv``         per setting and method
``results/tables/tufold/cross_fold.tsv``      run k evaluated on fold j

The cross-fold matrix is not a result about TU-Fold; it is a check that the
run-to-fold pairing we read off the configs is the one the scores support.

Usage::

    python scripts/audit/tufold_audit.py --jobs 26
    python scripts/audit/tufold_audit.py --skip-model   # baselines only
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

from rba5 import tufold  # noqa: E402
from rba5 import stats  # noqa: E402
from rba5.nnsearch import mask_query, prepare_templates, search_one  # noqa: E402
from rba5.nn_baseline import Template, encode  # noqa: E402
from rba5.transfer import transfer_pairs  # noqa: E402

OUT = ROOT / "results" / "tables" / "tufold"

_T: list = []
_TP: dict = {}
_EX: dict = {}


def _init(templates, tpairs, exact):
    global _T, _TP, _EX
    _T, _TP, _EX = templates, tpairs, exact


def _work(item):
    rna_id, seq, ref, setting = item
    rows = []
    hits = search_one(mask_query(seq), _T, top_k=1, query_masked=True)
    h = hits[0] if hits else None
    for method, filtered in (("B1", False), ("B1f", True)):
        if h is None:
            continue
        pred, _stats = transfer_pairs(
            seq, _TP[h.template_id], complementarity_filter=filtered)
        p, r, f1 = tufold.f1_tufold(set(pred), ref)
        rows.append({
            "setting": setting, "rna_id": rna_id, "method": method,
            "length": len(seq), "n_ref_pairs": len(ref),
            "nn_identity": round(h.identity, 9), "nn_template": h.template_id,
            "abstained": 0, "n_pred_pairs": len(pred),
            "f1": round(f1, 9), "precision": round(p, 9), "recall": round(r, 9),
            "pairs": encode(pred),
        })
    tid = _EX.get(seq)
    if tid is None:
        rows.append({"setting": setting, "rna_id": rna_id, "method": "B_exact",
                     "length": len(seq), "n_ref_pairs": len(ref),
                     "nn_identity": "", "nn_template": "", "abstained": 1,
                     "n_pred_pairs": 0, "f1": "", "precision": "", "recall": "",
                     "pairs": ""})
    else:
        pred = set(_TP[tid].pairs)
        p, r, f1 = tufold.f1_tufold(pred, ref)
        rows.append({"setting": setting, "rna_id": rna_id, "method": "B_exact",
                     "length": len(seq), "n_ref_pairs": len(ref),
                     "nn_identity": 1.0, "nn_template": tid, "abstained": 0,
                     "n_pred_pairs": len(pred), "f1": round(f1, 9),
                     "precision": round(p, 9), "recall": round(r, 9),
                     "pairs": encode(pred)})
    return rows


def training_pool(fold: int) -> dict[str, dict]:
    """The union of both length caps' train partitions, as the config says."""
    pool: dict[str, dict] = {}
    for cap in tufold.CAPS:
        pool.update(tufold.load_partition(fold, cap, "train"))
    return pool


def run_baselines(fold: int, cap: str, jobs: int) -> pd.DataFrame:
    train = training_pool(fold)
    test = tufold.load_partition(fold, cap, "test")
    if not test:
        return pd.DataFrame()

    templates = prepare_templates({i: v["sequence"] for i, v in train.items()})
    tpairs = {i: Template(rna_id=i, seq=v["sequence"],
                          pairs=frozenset(v["pairs"]))
              for i, v in train.items()}
    exact: dict[str, str] = {}
    for i in sorted(train):
        exact.setdefault(train[i]["sequence"], i)

    setting = f"tufold_fold{fold}_{cap}"
    items = [(i, v["sequence"], set(v["pairs"]), setting)
             for i, v in sorted(test.items())]
    print(f"  {setting}: {len(items)} test x {len(templates)} train", flush=True)

    t0 = time.time()
    rows = []
    if jobs > 1:
        with mp.Pool(jobs, initializer=_init, initargs=(templates, tpairs, exact)) as pool:
            for out in pool.imap_unordered(_work, items, chunksize=4):
                rows.extend(out)
    else:
        _init(templates, tpairs, exact)
        for it in items:
            rows.extend(_work(it))
    print(f"  {setting}: baselines in {time.time() - t0:.0f}s", flush=True)
    return pd.DataFrame(rows)


def run_model(fold: int, cap: str, run: int | None = None) -> pd.DataFrame:
    """TU-Fold's released weights on one test partition, via their own Model."""
    import numpy as np
    import torch

    sys.path.insert(0, "/data/rba5/vendor/tu_fold")
    from model import Model  # noqa: E402  (their module)

    run = fold if run is None else run
    wdir = tufold.WEIGHTS / f"run_{run}"
    import json
    cfg = json.load((wdir / "config.json").open())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = Model(num_embeddings=cfg["num_embeddings"], padding_idx=cfg["padding_idx"],
                d_model=cfg["d_model"], h=cfg["h"], d_ff=cfg["d_ff"], N=cfg["N"],
                seq_len=cfg["seq_len"]).to(device)
    net.load_state_dict(torch.load(wdir / "model_state_dict.pt", map_location=device))
    net.eval()

    test = tufold.load_partition(fold, cap, "test")
    setting = f"tufold_fold{fold}_{cap}"
    rows = []
    inv = {v: k for k, v in tufold.TOKENS.items()}
    with torch.no_grad():
        for rna_id, v in sorted(test.items()):
            seq = v["sequence"]
            L = len(seq)
            x = torch.zeros(1, cfg["seq_len"], dtype=torch.long, device=device)
            x[0, :L] = torch.tensor([inv[c] for c in seq], device=device)
            out = net(x).squeeze(0)[:L, :L].cpu().numpy()
            pred = {(i + 1, j + 1) for i in range(L) for j in range(i + 1, L)
                    if out[i, j] > 0}
            p, r, f1 = tufold.f1_tufold(pred, set(v["pairs"]))
            rows.append({"setting": setting, "rna_id": rna_id,
                         "method": "TU-Fold" if run == fold else f"TU-Fold_run{run}",
                         "length": L, "n_ref_pairs": len(v["pairs"]),
                         "nn_identity": "", "nn_template": "", "abstained": 0,
                         "n_pred_pairs": len(pred), "f1": round(f1, 9),
                         "precision": round(p, 9), "recall": round(r, 9),
                         "pairs": encode(pred)})
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 4) // 4))
    ap.add_argument("--skip-model", action="store_true")
    ap.add_argument("--cross-fold", action="store_true",
                    help="also run every model on every fold, as a check")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    frames = []
    for fold in tufold.FOLDS:
        for cap in tufold.CAPS:
            frames.append(run_baselines(fold, cap, args.jobs))
            if not args.skip_model:
                frames.append(run_model(fold, cap))
    per = pd.concat([f for f in frames if not f.empty], ignore_index=True)
    per.to_csv(OUT / "per_sequence.tsv", sep="\t", index=False)
    print(f"wrote {(OUT / 'per_sequence.tsv').relative_to(ROOT)}")

    # Summary, and the paired contrast against the published method.
    fam = {r.rna_id: r.rna_id.split("_")[0] for r in per.itertuples()}
    rows = []
    for setting, g in per.groupby("setting"):
        scored = g[g.f1 != ""]
        for method, gm in scored.groupby("method"):
            f1 = pd.to_numeric(gm.f1)
            rows.append({"setting": setting, "method": method, "n": len(gm),
                         "coverage": round(len(gm) / g.rna_id.nunique(), 9),
                         "mean_f1": round(float(f1.mean()), 9),
                         "median_f1": round(float(f1.median()), 9)})
        if {"TU-Fold", "B1f"} <= set(scored.method):
            a = {r.rna_id: float(r.f1) for r in scored[scored.method == "B1f"].itertuples()}
            b = {r.rna_id: float(r.f1)
                 for r in scored[scored.method == "TU-Fold"].itertuples()}
            res = stats.paired_difference(a, b, fam, seed=20270102)
            rows.append({"setting": setting, "method": "B1f_minus_TU-Fold",
                         "n": res["n"], "coverage": "",
                         "mean_f1": round(res["diff"], 9), "median_f1": "",
                         "ci_low": round(res["ci_low"], 9),
                         "ci_high": round(res["ci_high"], 9),
                         "excludes_zero": res["excludes_zero"],
                         "n_family_clusters": res["n_cluster"]})
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "summary.tsv", sep="\t", index=False)
    print(summary.to_string(index=False))

    if args.cross_fold and not args.skip_model:
        cross = []
        for fold in tufold.FOLDS:
            for run in tufold.FOLDS:
                df = run_model(fold, "150", run=run)
                cross.append({"fold": fold, "run": run,
                              "mean_f1": round(float(pd.to_numeric(df.f1).mean()), 9)})
                print(f"  run {run} on fold {fold}: {cross[-1]['mean_f1']:.6f}")
        pd.DataFrame(cross).to_csv(OUT / "cross_fold.tsv", sep="\t", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
