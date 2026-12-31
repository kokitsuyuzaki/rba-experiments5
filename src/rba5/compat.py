"""Bit-exact replicas of the audited papers' own scoring code.

Each audited benchmark is scored by the rule its own authors used, so these
replicas matter more than any house style.  Every function here is checked
against the authors' released script on small data in ``tests/test_compat.py``.

MXfold2 (Sato, Akiyama & Sakakibara 2021, ``mxfold2/compbpseq.py`` and
``mxfold2/utils/avg-res.py`` of release v0.1.1):

* exact pair matching;
* when a reference position is paired in both structures but to different
  partners, the prediction is charged one FP *and* one FN;
* SEN, PPV and F are **0, not undefined**, when their denominator is 0 --
  a sequence with no reference pairs and no predicted pairs contributes 0 to
  the mean, it is not dropped;
* the published PPV/SEN/F are the **arithmetic means of the per-sequence
  values** (``avg-res.py`` calls ``DataFrame.describe``), not pooled counts.
  This is why Table 2's F of 0.575 is not the harmonic mean of its PPV 0.520
  and SEN 0.682 (which would be 0.590).

The paper's Methods section prints ``SEN = TP/(TP+TN)``; the released code uses
``TP/(TP+FN)``.  We follow the code and record the discrepancy in
``docs/audits/A01_MXfold2/notes.md``.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

Pair = tuple[int, int]


def pairs_to_mxfold2_table(pairs: Iterable[Pair], length: int) -> list[int]:
    """``compbpseq`` tables are 1-based with a dummy element at index 0."""
    table = [0] * (length + 1)
    for i, j in pairs:
        table[i] = j
        table[j] = i
    return table


def compare_bpseq(ref: Sequence[int], pred: Sequence[int]) -> tuple[int, int, int, int]:
    """Replica of ``mxfold2.compbpseq.compare_bpseq`` for table inputs."""
    if len(ref) != len(pred):
        raise ValueError("reference and prediction tables differ in length")
    L = len(ref) - 1
    tp = fp = fn = 0
    for i, (j1, j2) in enumerate(zip(ref, pred)):
        if j1 > 0 and i < j1:
            if j1 == j2:
                tp += 1
            elif j2 > 0 and i < j2:
                fp += 1
                fn += 1
            else:
                fn += 1
        elif j2 > 0 and i < j2:
            fp += 1
    tn = L * (L - 1) // 2 - tp - fp - fn
    return tp, tn, fp, fn


def accuracy(tp: int, tn: int, fp: int, fn: int) -> tuple[float, float, float, float]:
    """Replica of ``mxfold2.compbpseq.accuracy``; zeros, not NaNs."""
    sen = tp / (tp + fn) if tp + fn > 0.0 else 0.0
    ppv = tp / (tp + fp) if tp + fp > 0.0 else 0.0
    fval = 2 * sen * ppv / (sen + ppv) if sen + ppv > 0.0 else 0.0
    denom = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    mcc = ((tp * tn) - (fp * fn)) / math.sqrt(denom) if denom > 0.0 else 0.0
    return sen, ppv, fval, mcc


def score_mxfold2(pred_pairs: Iterable[Pair], ref_pairs: Iterable[Pair], length: int) -> dict[str, float]:
    """One sequence, scored exactly as MXfold2's released pipeline scores it."""
    ref = pairs_to_mxfold2_table(ref_pairs, length)
    pred = pairs_to_mxfold2_table(pred_pairs, length)
    tp, tn, fp, fn = compare_bpseq(ref, pred)
    sen, ppv, fval, mcc = accuracy(tp, tn, fp, fn)
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn, "sen": sen, "ppv": ppv, "f": fval, "mcc": mcc}


def aggregate_mxfold2(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    """Arithmetic mean of the per-sequence values, as ``avg-res.py`` reports."""
    if not rows:
        return {"n": 0, "ppv": float("nan"), "sen": float("nan"), "f": float("nan")}
    n = len(rows)
    return {
        "n": n,
        "ppv": sum(r["ppv"] for r in rows) / n,
        "sen": sum(r["sen"] for r in rows) / n,
        "f": sum(r["f"] for r in rows) / n,
        "mcc": sum(r["mcc"] for r in rows) / n,
    }
