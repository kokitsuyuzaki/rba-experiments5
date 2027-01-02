"""RiNALMo's ±1-tolerant scoring rule.

The rule is not ours and its leniency is the whole point of reproducing it,
so these tests pin the behaviour that makes it different from the strict
rule: a helix displaced by one position scores as correct, in both
directions, and an empty prediction scores zero rather than one.
"""
from __future__ import annotations

import pytest

from rba5.rinalmo import ss_f1


def test_identical_structures_score_one():
    pairs = [(1, 20), (2, 19), (3, 18)]
    assert ss_f1(pairs, pairs, 25)[2] == pytest.approx(1.0)


def test_one_end_of_a_pair_displaced_by_one_still_scores_one():
    """The rule's defining leniency, and its exact shape.

    ``_relax_ss`` dilates the contact map one step along each axis
    separately, so what is forgiven is a pair with *one* end moved by one:
    (5, 25) covers (4, 25), (6, 25), (5, 24) and (5, 26).  Moving both ends
    at once is a diagonal step and is not covered, which is why the strict
    and tolerant scores of a wholly shifted helix are both zero.  Getting
    this backwards would silently inflate every score computed under the
    rule, so it is pinned in both directions.
    """
    ref = [(5, 25), (6, 24), (7, 23)]
    one_end = [(6, 25), (7, 24), (8, 23)]
    assert ss_f1(one_end, ref, 30)[2] == pytest.approx(1.0)
    assert ss_f1(one_end, ref, 30, allow_flexible_pairings=False)[2] == 0.0

    both_ends = [(6, 26), (7, 25), (8, 24)]
    assert ss_f1(both_ends, ref, 30)[2] == 0.0


def test_a_displacement_of_two_is_not_forgiven():
    ref = [(5, 25), (6, 24), (7, 23)]
    shifted = [(7, 25), (8, 24), (9, 23)]
    assert ss_f1(shifted, ref, 32)[2] < 1.0


def test_empty_prediction_scores_zero_not_one():
    """Unlike the sinc-lab rule, an empty prediction is not rewarded.

    Against an empty reference both precision and recall are 0, their sum is
    below the 1e-5 guard, and the original returns 0.0.  That differs from
    ``f1_strict``, which treats empty against empty as a perfect score, and
    the difference changes which baseline looks better on structureless RNAs.
    """
    assert ss_f1([], [(1, 10)], 15)[2] == 0.0
    assert ss_f1([], [], 15)[2] == 0.0


def test_precision_and_recall_relax_different_sides():
    """One extra predicted pair next to a true one is forgiven; a lone one is not."""
    ref = [(3, 18)]
    near = [(3, 18), (4, 18)]
    far = [(3, 18), (8, 13)]
    assert ss_f1(near, ref, 22)[0] == pytest.approx(1.0)
    assert ss_f1(far, ref, 22)[0] == pytest.approx(0.5)


def test_matches_rinalmos_own_implementation():
    """Ours against theirs on random structures, where theirs can be imported."""
    from rba5.rinalmo import check_against_source
    try:
        assert check_against_source(n=25) == 25
    except ImportError:
        pytest.skip("RiNALMo source is not installed in this environment")
