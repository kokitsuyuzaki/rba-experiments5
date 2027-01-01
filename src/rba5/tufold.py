"""Loader for TU-Fold's RNA8F release (round 5 §4).

Release ``v0.0.1`` of https://github.com/ygjiyn/tu_fold ships the dataset as
one pair of ``.npy`` files per RNA --- ``<name>_x.npy``, an integer token
array, and ``<name>_y.npy``, an ``(n, 2)`` array of paired positions --- under
``dataset_fold_{1,2,3}/{150,500}/{train,valid,test}``.  Three folds, two
length caps, explicit partitions: everything the audit needs to rebuild the
evaluation condition, once the tokens are decoded.

The token alphabet
------------------
``config.json`` says ``num_embeddings=5, padding_idx=0``, so tokens 1-4 are
the four bases, but the release does not say in which order.  Two of the 24
orders explain the reference pairs equally well (0.9986 of pairs canonical),
because relabelling A<->C and U<->G together preserves complementarity.  They
were separated against data already in this project: decoding eight of the
test 5S rRNAs under each and aligning them to ArchiveII's 5S sequences gives
mean identity 0.844 under ``1->A 2->U 3->C 4->G``, with two exact hits, and
0.488 under the alternative.  That is not a close call, and it is recorded
here rather than in a comment in a script because every sequence in this
audit depends on it.

The metric
----------
``exp_main.py`` computes per-sample precision and recall over the whole L x L
matrix and macro-averages the per-sample F1.  The labels are symmetric-closed
(27 pairs appear as 54 rows) and the model's evaluation branch returns a
symmetric 0/1 matrix, so that is ordinary pairwise F1 per RNA, averaged over
RNAs --- with one wrinkle kept in :func:`f1_tufold`: their ``1e-10`` smoothing
makes an RNA with no reference pairs and no prediction score 0, not 1.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

#: Token to base, determined as described in the module docstring.
TOKENS = {1: "A", 2: "U", 3: "C", 4: "G"}

DATA = Path(os.environ.get("RBA5_DATA_ROOT", "/data/rba5")) / "raw" / "tufold"
DATASETS = DATA / "extract" / "datasets"
WEIGHTS = DATA / "extract" / "model_weights"

FOLDS = (1, 2, 3)
CAPS = ("150", "500")
PARTITIONS = ("train", "valid", "test")


def part_dir(fold: int, cap: str, partition: str) -> Path:
    return DATASETS / f"dataset_fold_{fold}" / cap / partition


def decode(tokens: np.ndarray) -> str:
    return "".join(TOKENS[int(t)] for t in tokens)


def load_partition(fold: int, cap: str, partition: str) -> dict[str, dict]:
    """``{rna_id: {"sequence": str, "pairs": set[(i, j)] 1-indexed}}``.

    Ids are the file stem without ``_x``, which carries the family and the
    length: ``5srrna_106_0_0000002622``.  Pairs are returned 1-indexed and
    deduplicated to one orientation, which is this project's convention; the
    release stores both orientations, 0-indexed.
    """
    out: dict[str, dict] = {}
    d = part_dir(fold, cap, partition)
    if not d.is_dir():
        return out
    for xp in sorted(d.glob("*_x.npy")):
        name = xp.name[: -len("_x.npy")]
        yp = d / f"{name}_y.npy"
        x = np.load(xp)
        y = np.load(yp) if yp.exists() else np.zeros((0, 2), dtype=int)
        pairs = set()
        for i, j in (y.tolist() if y.size else []):
            a, b = int(i) + 1, int(j) + 1
            if a < b:
                pairs.add((a, b))
        out[name] = {"sequence": decode(x), "pairs": pairs,
                     "family": name.split("_")[0], "length": len(x)}
    return out


def f1_tufold(pred: set, ref: set) -> tuple[float, float, float]:
    """TU-Fold's own per-sample score: (precision, recall, F1).

    Their formula with the ``1e-10`` terms, so an RNA with no reference pairs
    scores 0 rather than the 1.0 that sinc-lab's ``f1_strict`` would give it.
    Which convention applies changes nothing here --- every RNA8F reference
    has pairs --- but the audit's rule is to score a paper the way the paper
    scores itself, including where it does not matter.
    """
    tp = len(pred & ref)
    fp = len(pred - ref)
    fn = len(ref - pred)
    p = tp / (tp + fp + 1e-10)
    r = tp / (tp + fn + 1e-10)
    return p, r, 2 * p * r / (p + r + 1e-10)
