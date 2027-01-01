#!/usr/bin/env python
"""1-NN structure transfer and the exact-match dictionary on the five
rna-llm-folding evaluation settings (Zablocki et al. 2025).

For every test RNA in every setting, this aligns the query against *every*
RNA in the training set that the setting's own run script defines, and
transfers the nearest template's pairs.  The search is exhaustive: the
"maximum identity to the training set" column is exact by construction.

Baselines written
-----------------
``B1``
    Nearest template's pairs carried over the global alignment.
``B1f``
    The same with the canonical-complementarity filter, which is the
    pre-declared primary baseline of this project.
``B_exact``
    The dictionary: if the query's sequence occurs verbatim in the training
    set, return that training RNA's reference pairs; otherwise abstain.
    Where several training RNAs share the sequence, the one with the
    lexicographically smallest id is used.  That rule never consults the
    reference structure, so the baseline cannot peek at the answer when it
    chooses among duplicates.  Abstentions are recorded as abstentions, not
    as zeros, and coverage is reported beside the score.

Resumability
------------
One output file per (setting, fold).  A fold whose file already exists is
skipped unless ``--force``.  The expensive part is the alignment, so this
matters: ArchiveII leave-one-family-out alone is about 12 million global
alignments.

Usage::

    python scripts/audit/rnallm_baselines.py --settings PDB-RNA
    python scripts/audit/rnallm_baselines.py --jobs 8
"""
from __future__ import annotations

import argparse
import dataclasses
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
from rba5.transfer import transfer_pairs  # noqa: E402


@dataclasses.dataclass(frozen=True)
class Template:
    """A template for :func:`transfer_pairs`, without the one-partner rule.

    ``rba5.formats.RNA`` enforces that each nucleotide has at most one
    partner.  That is right for the reference structures this project was
    built on, but 171 of the 203 PDB-RNA structures contain base triples, so
    a validated container cannot hold them and dropping the offending pairs
    would quietly change the baseline.

    Transferring from a multiplet template is still well defined: every
    template pair is mapped through the alignment and ``transfer_pairs`` then
    applies its own greedy one-partner-per-nucleotide resolution to the
    *output*.  So the predicted structure obeys the rule even when the
    template does not, and no reference pair is discarded on the way in.
    """

    rna_id: str
    seq: str
    pairs: frozenset[tuple[int, int]]

OUT = ROOT / "results" / "predictions" / "rnallm"

COLUMNS = [
    "setting", "fold", "rna_id", "method", "length", "n_ref_pairs",
    "nn_identity", "nn_template", "nn_template_family",
    "abstained", "n_pred_pairs", "f1", "precision", "recall", "pairs",
]

_TEMPLATES: list[tuple[str, str]] = []
_TPAIRS: dict[str, RNA] = {}
_EXACT: dict[str, str] = {}


def _init(templates, tpairs, exact):
    global _TEMPLATES, _TPAIRS, _EXACT
    _TEMPLATES, _TPAIRS, _EXACT = templates, tpairs, exact


def encode(pairs) -> str:
    return ",".join(f"{i}-{j}" for i, j in sorted(pairs))


def _score(pred_pairs, ref_pairs) -> tuple[float, float, float]:
    """Score with the setting's own rule, which here is the repository's
    ``f1_strict``.  Pairs go in as lists because that function uses ``in``
    against a list and converting would change it on duplicates."""
    recall, precision, f1 = rnallm.f1_strict(
        [list(p) for p in sorted(ref_pairs)], [list(p) for p in sorted(pred_pairs)]
    )
    return f1, precision, recall


def _work(item):
    qid, qseq, ref_pairs, setting, fold = item
    rows = []
    ref = frozenset(ref_pairs)

    # --- B_exact: verbatim sequence lookup, abstaining when absent --------
    hit_id = _EXACT.get(qseq)
    if hit_id is None:
        rows.append({
            "setting": setting, "fold": fold, "rna_id": qid, "method": "B_exact",
            "length": len(qseq), "n_ref_pairs": len(ref), "nn_identity": "",
            "nn_template": "", "nn_template_family": "", "abstained": 1,
            "n_pred_pairs": "", "f1": "", "precision": "", "recall": "", "pairs": "",
        })
    else:
        pred = frozenset(_TPAIRS[hit_id].pairs)
        f1, pre, rec = _score(pred, ref)
        rows.append({
            "setting": setting, "fold": fold, "rna_id": qid, "method": "B_exact",
            "length": len(qseq), "n_ref_pairs": len(ref), "nn_identity": 1.0,
            "nn_template": hit_id, "nn_template_family": hit_id.split("_")[0],
            "abstained": 0, "n_pred_pairs": len(pred),
            "f1": round(f1, 9), "precision": round(pre, 9), "recall": round(rec, 9),
            "pairs": encode(pred),
        })

    # --- B1 / B1f: nearest template, carried over the alignment -----------
    hits = search_one(mask_query(qseq), _TEMPLATES, top_k=1, query_masked=True)
    if not hits:
        return rows
    h = hits[0]
    tmpl = _TPAIRS[h.template_id]
    for method, filt in (("B1", False), ("B1f", True)):
        pred, _stats = transfer_pairs(qseq, tmpl, complementarity_filter=filt)
        f1, pre, rec = _score(pred, ref)
        rows.append({
            "setting": setting, "fold": fold, "rna_id": qid, "method": method,
            "length": len(qseq), "n_ref_pairs": len(ref),
            "nn_identity": round(h.identity, 9), "nn_template": h.template_id,
            "nn_template_family": h.template_id.split("_")[0], "abstained": 0,
            "n_pred_pairs": len(pred), "f1": round(f1, 9),
            "precision": round(pre, 9), "recall": round(rec, 9), "pairs": encode(pred),
        })
    return rows


def run_fold(setting: str, fold, jobs: int, force: bool) -> None:
    tag = f"{setting}" + ("" if fold is None else f"_{fold}")
    path = OUT / f"{tag}.tsv.gz"
    if path.exists() and not force:
        print(f"  {tag}: already done, skipping")
        return

    cfg = rnallm.SETTINGS[setting]
    ref = rnallm.load_sequences(cfg["dataset"], rnallm.setting_repo(setting))
    test_ids, train_ids = rnallm.split_ids(setting, fold)

    train = ref.loc[train_ids]
    templates = prepare_templates({i: s for i, s in zip(train.index, train.sequence)})
    tpairs = {
        i: Template(rna_id=i, seq=s, pairs=frozenset(tuple(p) for p in rnallm.as_pairs(b)))
        for i, s, b in zip(train.index, train.sequence, train.base_pairs)
    }
    # Smallest id wins among duplicate sequences; the reference structure is
    # never consulted to make this choice.
    seq_by_id = dict(zip(train.index, train.sequence))
    exact: dict[str, str] = {}
    for i in sorted(train.index):
        exact.setdefault(seq_by_id[i], i)

    items = [
        (i, ref.sequence.loc[i], [tuple(p) for p in rnallm.as_pairs(ref.base_pairs.loc[i])],
         setting, "" if fold is None else fold)
        for i in test_ids
    ]
    print(f"  {tag}: {len(items)} queries x {len(templates)} templates", flush=True)

    t0 = time.time()
    rows = []
    if jobs > 1:
        with mp.Pool(jobs, initializer=_init, initargs=(templates, tpairs, exact)) as pool:
            for n, out in enumerate(pool.imap_unordered(_work, items, chunksize=4), 1):
                rows.extend(out)
                if n % 200 == 0:
                    el = time.time() - t0
                    print(f"    {n}/{len(items)}  {el:.0f}s  eta {el/n*(len(items)-n):.0f}s", flush=True)
    else:
        _init(templates, tpairs, exact)
        for n, it in enumerate(items, 1):
            rows.extend(_work(it))
            if n % 200 == 0:
                print(f"    {n}/{len(items)}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.gz")
    pd.DataFrame(rows, columns=COLUMNS).sort_values(["method", "rna_id"]).to_csv(
        tmp, sep="\t", index=False, compression="gzip")
    tmp.replace(path)
    print(f"  {tag}: wrote {path} in {time.time()-t0:.0f}s", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", nargs="*", default=list(rnallm.SETTINGS))
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 4) // 4))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    for setting in args.settings:
        print(f"=== {setting} ===", flush=True)
        for fold in rnallm.SETTINGS[setting]["folds"]:
            run_fold(setting, fold, args.jobs, args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
