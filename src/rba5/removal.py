"""Which training RNAs a similarity threshold removes.

Amendment A-20.  The rule is a property of the *training* RNA:

    remove(t)  iff  max over test q of identity(t, q) >= threshold

It is written here, once, rather than inline in the ablation scripts, because
it was previously implemented twice and wrongly in one of them: arm D took
the training RNAs that some test RNA named as its single nearest neighbour,
which drops a training RNA only when it wins a tie-break against every other
relative of that test RNA.

Identity is the project's global alignment identity, reached through
:mod:`rba5.nnsearch`, so a number here is the same number as everywhere else.
"""
from __future__ import annotations

from collections.abc import Mapping

from .nnsearch import mask_query, prepare_templates, search_one


def max_identity_to(
    train: Mapping[str, str],
    test: Mapping[str, str],
) -> dict[str, float]:
    """Each training RNA's maximum identity to any RNA in ``test``.

    Exhaustive: every training RNA is aligned against every test RNA.  For
    the full ArchiveII folds use ``scripts/ablation/train_max_identity.py``,
    which does the same thing across processes and caches the result; this
    function is the definition and is what the tests exercise.
    """
    templates = prepare_templates(dict(test))
    out: dict[str, float] = {}
    for tid, seq in train.items():
        hits = search_one(mask_query(seq), templates, top_k=1, query_masked=True)
        out[tid] = hits[0].identity if hits else float("nan")
    return out


def remove_above(identities: Mapping[str, float], threshold: float) -> list[str]:
    """The ids at or above ``threshold``, sorted.

    At or above: a training RNA exactly on the threshold is removed.  The
    boundary is stated in one place because two call sites once disagreed
    about it.
    """
    return sorted(i for i, v in identities.items() if v == v and v >= threshold)


def survivors_above(
    identities: Mapping[str, float],
    kept: set[str] | frozenset[str],
    threshold: float,
) -> list[str]:
    """Kept training RNAs that are still at or above ``threshold``.

    The arm's guarantee, checked from the outside: this must be empty after
    a removal at ``threshold``.  ``scripts/ablation/verify_removal_arms.py``
    calls it on the real folds; the unit tests call it on five RNAs.
    """
    return sorted(i for i in kept
                  if identities.get(i, float("nan")) == identities.get(i, float("nan"))
                  and identities.get(i, 0.0) >= threshold)
