"""RiNALMo's ArchiveII family splits, and its own scoring rule.

Round 5 §4.  RiNALMo (Penić et al.) fine-tunes a 650M-parameter RNA language
model once per held-out ArchiveII family and publishes nine checkpoints, one
per family.  The splits are not reconstructed by guesswork: they come from
``ct-splits.tar.gz``, the archive the code itself downloads
(``rinalmo/resources/remote_data.json`` ->
``github.com/marcellszi/dl-rna/releases/download/Data/ct-splits.tar.gz``),
so ``fam-fold/<family>/{train,valid,test}`` is the paper's own partition.

Two things about the protocol matter for the baseline.

The supervised training set is ``train`` alone.  ``SecondaryStructureDataModule``
builds ``train_dataset`` from ``train`` and ``val_dataset`` from ``valid``, and
only the first feeds ``train_dataloader``.  This is the same distinction that
amendment A-21 turned on for sincFold, and the template pool follows it: the
validation partition is not a template.  Checkpoints were written every epoch
with ``save_top_k=-1``, so which epoch the released weights come from is not
recorded in the code; where that matters it is said rather than assumed.

The metric is not the one the rest of this audit uses.  ``ss_f1`` in
``rinalmo/utils/sec_struct.py`` allows a pairing to be off by one: recall
dilates the *prediction* by one position in each direction before comparing,
precision dilates the *reference*.  A prediction that puts a helix one base
off therefore scores as correct, in both directions.  It is reimplemented
here rather than imported because importing it drags in torch, lightning and
a 650M-parameter model definition; ``check_against_source`` asserts the two
agree where both can run.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

DATA = Path(os.environ.get("RBA5_DATA_ROOT", "/data/rba5")) / "vendor" / "rinalmo_data"
CT = DATA / "ct" / "fam-fold"
WEIGHTS = (Path(os.environ.get("RBA5_DATA_ROOT", "/data/rba5"))
           / "vendor" / "rinalmo_weights")

#: The nine held-out families, spelled as the checkpoints and directories are.
FAMILIES = ("5s", "16s", "23s", "grp1", "srp", "telomerase", "tmRNA",
            "tRNA", "RNaseP")
PARTITIONS = ("train", "valid", "test")


def read_ct(path: Path) -> tuple[str, list[tuple[int, int]]]:
    """Sequence and 1-indexed pairs from one CT file.

    The header line is ``<length> <title>``; each body row is
    ``index base prev next partner index``.  A partner of 0 means unpaired.
    Each pair is returned once, with the smaller index first.
    """
    seq: list[str] = []
    pairs: set[tuple[int, int]] = set()
    with path.open() as fh:
        next(fh, None)
        for line in fh:
            parts = line.split()
            if len(parts) < 5:
                continue
            i, base, partner = int(parts[0]), parts[1], int(parts[4])
            seq.append(base.upper().replace("T", "U"))
            if partner:
                pairs.add((min(i, partner), max(i, partner)))
    return "".join(seq), sorted(pairs)


def load_partition(family: str, partition: str) -> dict[str, dict]:
    """Every RNA in one family's partition, keyed by file stem."""
    d = CT / family / partition
    out: dict[str, dict] = {}
    for p in sorted(d.glob("*.ct")):
        seq, pairs = read_ct(p)
        out[p.stem] = {"sequence": seq, "pairs": pairs,
                       "family": family, "length": len(seq)}
    return out


def _pairs_to_matrix(pairs, length: int) -> np.ndarray:
    m = np.zeros((length, length), dtype=np.int8)
    for i, j in pairs:
        if 1 <= i <= length and 1 <= j <= length:
            m[i - 1, j - 1] = 1
            m[j - 1, i - 1] = 1
    return m


def _relax(mat: np.ndarray) -> np.ndarray:
    """RiNALMo's ``_relax_ss``: dilate by one position along both axes.

    Padding first and trimming after is what keeps the roll from wrapping
    round the edges, and is copied from the original for that reason.
    """
    padded = np.pad(mat, ((1, 1), (1, 1)), mode="constant")
    relaxed = padded + (
        np.roll(padded, 1, axis=-1) + np.roll(padded, -1, axis=-1)
        + np.roll(padded, 1, axis=-2) + np.roll(padded, -1, axis=-2))
    return np.clip(relaxed[1:-1, 1:-1], 0, 1)


def ss_f1(pred_pairs, ref_pairs, length: int,
          allow_flexible_pairings: bool = True) -> tuple[float, float, float]:
    """RiNALMo's ``ss_f1``, returning precision, recall and F1.

    Recall dilates the prediction, precision dilates the reference; both are
    read off the strict upper triangle, as in the original.  When precision
    and recall are both below 1e-5 the original returns 0.0, which is what
    an empty prediction against a non-empty reference scores.
    """
    ref = _pairs_to_matrix(ref_pairs, length)
    pred = _pairs_to_matrix(pred_pairs, length)
    iu = np.triu_indices(length, k=1)

    r_pred = _relax(pred) if allow_flexible_pairings else pred
    tp_recall = int((ref[iu] * r_pred[iu]).sum())
    n_ref = int(ref[iu].sum())
    recall = tp_recall / n_ref if n_ref else 0.0

    r_ref = _relax(ref) if allow_flexible_pairings else ref
    tp_prec = int((r_ref[iu] * pred[iu]).sum())
    n_pred = int(pred[iu].sum())
    precision = tp_prec / n_pred if n_pred else 0.0

    if precision + recall < 1e-5:
        return precision, recall, 0.0
    return precision, recall, 2 * precision * recall / (precision + recall)


def check_against_source(n: int = 25, seed: int = 20270106) -> int:
    """Compare this implementation with RiNALMo's own, on random matrices.

    Returns the number of cases checked.  Raises on any disagreement.  Run
    from an environment that has RiNALMo's dependencies; there is a test that
    skips when they are absent.
    """
    import sys
    sys.path.insert(0, str(Path(os.environ.get("RBA5_DATA_ROOT", "/data/rba5"))
                           / "vendor" / "RiNALMo"))
    from rinalmo.utils.sec_struct import ss_f1 as their_f1

    rng = np.random.default_rng(seed)
    checked = 0
    for _ in range(n):
        L = int(rng.integers(8, 60))
        ref_pairs, pred_pairs = [], []
        used: set[int] = set()
        for _k in range(int(rng.integers(0, L // 3 + 1))):
            i, j = sorted(rng.choice(np.arange(1, L + 1), 2, replace=False))
            if i in used or j in used or j - i < 4:
                continue
            used.update((i, j))
            ref_pairs.append((int(i), int(j)))
        used = set()
        for _k in range(int(rng.integers(0, L // 3 + 1))):
            i, j = sorted(rng.choice(np.arange(1, L + 1), 2, replace=False))
            if i in used or j in used or j - i < 4:
                continue
            used.update((i, j))
            pred_pairs.append((int(i), int(j)))
        mine = ss_f1(pred_pairs, ref_pairs, L)[2]
        theirs = float(their_f1(_pairs_to_matrix(ref_pairs, L),
                                _pairs_to_matrix(pred_pairs, L)))
        if abs(mine - theirs) > 1e-9:
            raise AssertionError(
                f"ss_f1 disagrees at L={L}: ours {mine!r} theirs {theirs!r}")
        checked += 1
    return checked
