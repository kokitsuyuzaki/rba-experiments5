"""Checks on the fast neighbour search: it must agree with the slow path."""
from __future__ import annotations

import random

import pytest

from rba5.nnsearch import mask_query, mask_template, prepare_templates, search_one
from rba5.similarity import align_global, rank_neighbours


def _rand_seq(rng: random.Random, lo: int = 20, hi: int = 120) -> str:
    return "".join(rng.choice("ACGU") for _ in range(rng.randint(lo, hi)))


def test_fast_search_agrees_with_reference_alignment():
    """search_one must reproduce the reference alignment measures exactly."""
    rng = random.Random(0)
    for _ in range(60):
        q, t = _rand_seq(rng), _rand_seq(rng)
        hit = search_one(q, [("t", mask_template(t))], top_k=1)[0]
        aln = align_global(q, t)
        assert hit.aln_columns == aln.length
        assert hit.n_match == aln.n_identical
        assert hit.identity == pytest.approx(aln.identity)
        assert hit.identity_semiglobal == pytest.approx(aln.identity_semiglobal, nan_ok=True)
        assert hit.coverage == pytest.approx(aln.coverage())
        assert hit.score == aln.score


def test_fast_and_slow_pick_the_same_neighbour():
    rng = random.Random(1)
    templates = {f"t{i}": _rand_seq(rng) for i in range(40)}
    for _ in range(10):
        q = _rand_seq(rng)
        fast = search_one(q, prepare_templates(templates), top_k=3)
        slow = rank_neighbours(q, templates, top_k=3)
        assert [h.template_id for h in fast] == [n.template_id for n in slow]
        assert fast[0].identity == pytest.approx(slow[0].identity)


def test_near_duplicate_is_found_among_many():
    rng = random.Random(2)
    target = _rand_seq(rng, 80, 80)
    templates = {f"t{i}": _rand_seq(rng, 80, 80) for i in range(200)}
    templates["planted"] = target[:40] + "A" + target[41:]  # one substitution
    hits = search_one(target, prepare_templates(templates), top_k=1)
    assert hits[0].template_id == "planted"
    assert hits[0].identity >= 0.98


def test_ambiguous_nucleotides_never_match_each_other():
    hits = search_one("NNNN", [("t", mask_template("NNNN"))], top_k=1)
    assert hits[0].n_match == 0
    assert mask_query("NNNN") == "XXXX"
    assert mask_template("NNNN") == "ZZZZ"


def test_identity_denominator_penalises_length_mismatch():
    q = "ACGUACGUAC"
    t = q + q  # template twice as long, query matches its first half exactly
    hit = search_one(q, [("t", mask_template(t))], top_k=1)[0]
    assert hit.identity == pytest.approx(0.5)
    assert hit.identity_semiglobal == pytest.approx(1.0)


def test_ties_are_broken_deterministically():
    templates = {"b": "ACGUACGU", "a": "ACGUACGU", "c": "ACGUACGU"}
    for _ in range(5):
        hits = search_one("ACGUACGU", prepare_templates(templates), top_k=3)
        assert [h.template_id for h in hits] == ["a", "b", "c"]
