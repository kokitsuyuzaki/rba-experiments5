"""Scoring tests: exact vs shift-tolerant matching, aggregation."""
from __future__ import annotations

import math

import pytest

from rba5.scoring import Counts, aggregate, count_pairs, score


def test_perfect_prediction():
    ref = {(1, 10), (2, 9)}
    s = score(ref, ref)
    assert s["precision"] == 1.0 and s["recall"] == 1.0 and s["f1"] == 1.0


def test_empty_prediction_gives_nan_precision():
    s = score(set(), {(1, 10)})
    assert math.isnan(s["precision"])
    assert s["recall"] == 0.0
    assert math.isnan(s["f1"])


def test_empty_reference_gives_nan_recall():
    s = score({(1, 10)}, set())
    assert s["precision"] == 0.0
    assert math.isnan(s["recall"])


def test_both_empty():
    s = score(set(), set())
    assert math.isnan(s["f1"])


def test_counts_arithmetic():
    c = count_pairs({(1, 10), (3, 8)}, {(1, 10), (4, 7)})
    assert (c.tp, c.fp, c.fn) == (1, 1, 1)
    assert c.f1 == pytest.approx(0.5)


def test_shift_tolerance_accepts_one_off():
    ref = {(1, 10)}
    assert count_pairs({(2, 10)}, ref, rule="shift").tp == 1
    assert count_pairs({(1, 11)}, ref, rule="shift").tp == 1
    assert count_pairs({(1, 10)}, ref, rule="shift").tp == 1
    # two nucleotides away is not forgiven
    assert count_pairs({(3, 10)}, ref, rule="shift").tp == 0
    # and both ends shifted at once is not forgiven either
    assert count_pairs({(2, 11)}, ref, rule="shift").tp == 0


def test_shift_tolerance_is_a_matching_not_a_count():
    # Two predicted pairs both within one nt of the same single reference pair
    # must yield one true positive, not two.
    ref = {(1, 10)}
    c = count_pairs({(1, 9), (1, 11)}, ref, rule="shift")
    assert c.tp == 1 and c.fp == 1


def test_exact_is_stricter_than_shift():
    ref = {(1, 10), (20, 30)}
    pred = {(2, 10), (20, 30)}
    assert count_pairs(pred, ref, rule="exact").tp == 1
    assert count_pairs(pred, ref, rule="shift").tp == 2


def test_mcc_needs_length():
    s = score({(1, 10)}, {(1, 10)}, length=20)
    assert s["mcc"] == pytest.approx(1.0)


def test_mcc_zero_for_disjoint():
    c = count_pairs({(1, 10)}, {(2, 20)}, length=30)
    assert c.mcc < 0


def test_aggregate_macro_vs_micro_differ():
    rows = [
        {"tp": 1, "fp": 0, "fn": 0, "f1": 1.0, "precision": 1.0, "recall": 1.0},
        {"tp": 0, "fp": 10, "fn": 10, "f1": 0.0, "precision": 0.0, "recall": 0.0},
    ]
    macro = aggregate(rows, how="macro")
    micro = aggregate(rows, how="micro")
    assert macro["f1"] == pytest.approx(0.5)
    assert micro["f1"] == pytest.approx(2 * 1 / (2 * 1 + 10 + 10))
    assert macro["n"] == micro["n"] == 2


def test_aggregate_family_weights_families_equally():
    rows = [
        {"tp": 1, "fp": 0, "fn": 0, "f1": 1.0, "precision": 1.0, "recall": 1.0, "family": "a"},
        {"tp": 1, "fp": 0, "fn": 0, "f1": 1.0, "precision": 1.0, "recall": 1.0, "family": "a"},
        {"tp": 0, "fp": 1, "fn": 1, "f1": 0.0, "precision": 0.0, "recall": 0.0, "family": "b"},
    ]
    fam = aggregate(rows, how="family")
    assert fam["f1"] == pytest.approx(0.5)
    assert fam["n_family"] == 2
    assert aggregate(rows, how="macro")["f1"] == pytest.approx(2 / 3)


def test_nan_f1_excluded_from_macro_mean():
    rows = [
        {"tp": 1, "fp": 0, "fn": 0, "f1": 1.0, "precision": 1.0, "recall": 1.0},
        {"tp": 0, "fp": 0, "fn": 0, "f1": float("nan"), "precision": float("nan"), "recall": float("nan")},
    ]
    assert aggregate(rows, how="macro")["f1"] == pytest.approx(1.0)


def test_unknown_rule_raises():
    with pytest.raises(ValueError):
        count_pairs(set(), set(), rule="fuzzy")


def test_counts_add():
    assert (Counts(1, 2, 3) + Counts(10, 20, 30)) == Counts(11, 22, 33)
