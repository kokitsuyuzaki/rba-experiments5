"""Shared worker for running the 1-NN baselines on an arbitrary split.

``scripts/audit/rnallm_baselines.py`` and ``scripts/audit/bpfold_baselines.py``
both need the same three things computed for each test RNA against a given
template set: the exact-match dictionary, the nearest template, and the
transfer with and without the canonical filter.  Keeping one implementation
means the baselines cannot drift apart between audits, which matters because
the audit's whole claim rests on every paper being given the *same* baseline.

The caller supplies the split; this module knows nothing about where a
training set came from.
"""
from __future__ import annotations

import dataclasses
import multiprocessing as mp
import time
from collections.abc import Mapping, Sequence

from .nnsearch import mask_query, prepare_templates, search_one
from .rnallm import f1_strict
from .transfer import transfer_pairs

COLUMNS = [
    "setting", "fold", "rna_id", "method", "length", "n_ref_pairs",
    "nn_identity", "nn_template", "nn_template_family",
    "abstained", "n_pred_pairs", "f1", "precision", "recall", "pairs",
]


@dataclasses.dataclass(frozen=True)
class Template:
    """A template for :func:`rba5.transfer.transfer_pairs`, without the
    one-partner-per-nucleotide rule that :class:`rba5.formats.RNA` enforces.

    Some reference sets contain base triples -- 171 of the 203 PDB-RNA
    structures do -- so a validated container cannot hold them, and dropping
    the offending pairs would quietly change the baseline.  Transfer from such
    a template is still well defined: every template pair is mapped through
    the alignment and ``transfer_pairs`` applies its own greedy one-partner
    resolution to the *output*, so the prediction obeys the rule even when the
    template does not, and nothing is discarded on the way in.
    """

    rna_id: str
    seq: str
    pairs: frozenset[tuple[int, int]]


_TEMPLATES: list[tuple[str, str]] = []
_TPAIRS: dict[str, Template] = {}
_EXACT: dict[str, str] = {}


def _init(templates, tpairs, exact):
    global _TEMPLATES, _TPAIRS, _EXACT
    _TEMPLATES, _TPAIRS, _EXACT = templates, tpairs, exact


def encode(pairs) -> str:
    return ",".join(f"{i}-{j}" for i, j in sorted(pairs))


def _score(pred_pairs, ref_pairs):
    """Score with the sinc-lab ``f1_strict``, which is also what BPfold's own
    evaluation reduces to for exact base-pair matching."""
    recall, precision, f1 = f1_strict(
        [list(p) for p in sorted(ref_pairs)], [list(p) for p in sorted(pred_pairs)]
    )
    return f1, precision, recall


def _work(item):
    qid, qseq, ref_pairs, setting, fold = item
    rows = []
    # Callers hand reference pairs in whichever shape their source uses: bpseq
    # readers give lists, CSV readers give tuples.  Coerce here so one worker
    # serves both without each caller having to remember.
    ref = frozenset(tuple(p) for p in ref_pairs)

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


def build_templates(seqs: Mapping[str, str], pairs: Mapping[str, Sequence]):
    """``(search list, template objects, exact-match dictionary)``.

    Among duplicate sequences the lexicographically smallest id wins.  That
    rule never consults a reference structure, so the dictionary baseline
    cannot peek at the answer when it chooses between duplicates.
    """
    templates = prepare_templates(dict(seqs))
    tpairs = {
        i: Template(rna_id=i, seq=s, pairs=frozenset(tuple(p) for p in pairs[i]))
        for i, s in seqs.items()
    }
    exact: dict[str, str] = {}
    for i in sorted(seqs):
        exact.setdefault(seqs[i], i)
    return templates, tpairs, exact


def run(items, templates, tpairs, exact, *, jobs: int = 1, label: str = "") -> list[dict]:
    """Run the baselines over ``items`` of ``(id, seq, ref_pairs, setting, fold)``."""
    t0 = time.time()
    rows: list[dict] = []
    if jobs > 1:
        with mp.Pool(jobs, initializer=_init, initargs=(templates, tpairs, exact)) as pool:
            for n, out in enumerate(pool.imap_unordered(_work, items, chunksize=4), 1):
                rows.extend(out)
                if n % 500 == 0:
                    el = time.time() - t0
                    print(f"    {label} {n}/{len(items)}  {el:.0f}s  "
                          f"eta {el / n * (len(items) - n):.0f}s", flush=True)
    else:
        _init(templates, tpairs, exact)
        for it in items:
            rows.extend(_work(it))
    return rows
