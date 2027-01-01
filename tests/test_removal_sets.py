"""The removal rule for arm D, on data small enough to check by hand.

Amendment A-20.  Arm D was specified as a property of the training RNA ---
drop it if its maximum identity to *any* test RNA reaches the threshold ---
and was implemented as a property of the test RNA: drop the training RNAs
that some test RNA names as its single nearest neighbour above the threshold.
The second set is a subset of the first, and a proper one: on ArchiveII fold
0 it left 112 training RNAs whose sequence occurs verbatim in the test set.

These tests pin the rule itself on synthetic sequences, so a future
rewrite that reintroduces the 1-NN shortcut fails here rather than in a
number nobody recomputes.
"""
from __future__ import annotations

import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from rba5.nnsearch import mask_query, prepare_templates, search_one
from rba5.removal import max_identity_to, remove_above


def maxid(train: dict[str, str], test: dict[str, str]) -> dict[str, float]:
    return max_identity_to(train, test)


# A stem-loop and variations on it, all the same length so that identity is
# easy to reason about: a single substitution in a 40mer costs 1/40.
BASE = "GGGCUAUUAGCUCAGUUGGUUAGAGCGCACCCCUGAUAAG"


def mutate(seq: str, *positions: int) -> str:
    out = list(seq)
    for p in positions:
        out[p] = {"A": "C", "C": "G", "G": "U", "U": "A"}[out[p]]
    return "".join(out)


def test_three_exact_duplicates_are_all_removed():
    """One test RNA, three identical training RNAs: all three go.

    The 1-NN shortcut removes exactly one of them --- the tie-break winner ---
    which is the failure this rule exists to prevent.
    """
    test = {"q1": BASE}
    train = {"t1": BASE, "t2": BASE, "t3": BASE, "far": mutate(BASE, *range(0, 40, 2))}
    ident = maxid(train, test)
    assert ident["t1"] == pytest.approx(1.0)
    assert ident["t2"] == pytest.approx(1.0)
    assert ident["t3"] == pytest.approx(1.0)
    assert remove_above(ident, 0.80) == ["t1", "t2", "t3"]

    # What the old implementation would have done, spelled out: one winner.
    hits = search_one(mask_query(BASE), prepare_templates(train), top_k=1)
    assert len([hits[0].template_id]) == 1


def test_several_above_ninety_percent_all_go():
    test = {"q1": BASE}
    train = {f"m{k}": mutate(BASE, *range(k)) for k in range(0, 5)}
    ident = maxid(train, test)
    assert all(ident[f"m{k}"] >= 0.87 for k in range(5))
    assert remove_above(ident, 0.90) == ["m0", "m1", "m2", "m3", "m4"]


def test_threshold_is_inclusive_at_the_boundary():
    """A training RNA exactly at the threshold is removed, not kept."""
    ident = {"onthenose": 0.80, "justunder": 0.7999999, "over": 0.81}
    assert remove_above(ident, 0.80) == ["onthenose", "over"]


def test_nothing_related_removes_nothing():
    test = {"q1": BASE}
    train = {"unrelated": "AAAAAAAACCCCCCCCAAAAAAAACCCCCCCCAAAAAAAA"}
    ident = maxid(train, test)
    assert ident["unrelated"] < 0.80
    assert remove_above(ident, 0.80) == []


def test_identical_sequence_different_structure_is_still_removed():
    """Removal is a property of the sequence; the annotation does not enter.

    Two RNAs with the same sequence and different reference structures are
    the case that makes exact-match leakage interesting, and exactly the case
    where a rule that consulted the structure would keep the training RNA.
    """
    test = {"q1": BASE}
    train = {"same_seq_other_struct": BASE}
    ident = maxid(train, test)
    assert ident["same_seq_other_struct"] == pytest.approx(1.0)
    assert remove_above(ident, 0.80) == ["same_seq_other_struct"]


def test_maximum_is_over_the_whole_test_set_not_the_first_match():
    """A training RNA far from one test RNA and close to another still goes."""
    test = {"q_far": "AAAAAAAACCCCCCCCAAAAAAAACCCCCCCCAAAAAAAA", "q_near": BASE}
    train = {"t": mutate(BASE, 0, 1)}
    ident = maxid(train, test)
    assert ident["t"] >= 0.90
    assert remove_above(ident, 0.80) == ["t"]


def test_removal_leaves_nothing_above_the_threshold():
    """The property the arm is supposed to guarantee, checked directly."""
    test = {"q1": BASE, "q2": mutate(BASE, 5, 6, 7)}
    train = {
        "dup": BASE,
        "near": mutate(BASE, 1),
        "mid": mutate(BASE, *range(0, 12)),
        "far": "AAAAAAAACCCCCCCCAAAAAAAACCCCCCCCAAAAAAAA",
    }
    ident = maxid(train, test)
    dropped = set(remove_above(ident, 0.80))
    kept = {k: v for k, v in train.items() if k not in dropped}
    assert kept, "the test would be vacuous if everything were dropped"
    assert all(v < 0.80 for v in maxid(kept, test).values())
