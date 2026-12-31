"""The nearest-neighbour tie-break has exactly one definition.

Three analysis scripts used to carry their own copy of the rule, written as
``-abs(template_length)`` instead of ``abs(template_length - query_length)``.
Because lengths are positive that silently ranked by "shortest template
anywhere" and dropped the template-id tiebreak, so ties fell to whatever order
the candidate list happened to arrive in.  On TS0 it changed the template
chosen for at least three test RNAs.  These tests pin the rule itself, so a
fourth copy cannot drift again.
"""
from __future__ import annotations

import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from rba5 import nnsearch  # noqa: E402

# (template_id, identity, score, template_length)
A = ("tmpl_A", 0.90, 100.0, 100)
B = ("tmpl_B", 0.90, 100.0, 100)


def test_identity_dominates_everything():
    far_but_identical = ("x", 0.95, 1.0, 10_000)
    assert nnsearch.pick([A, far_but_identical], 100) == "x"


def test_score_breaks_an_identity_tie():
    lower_score = ("x", 0.90, 50.0, 100)
    assert nnsearch.pick([A, lower_score], 100) == "tmpl_A"


def test_length_closest_to_the_query_not_the_shortest_template():
    """The bug this file exists for.

    With a 300 nt query, a 290 nt template is nearer than a 20 nt one.  The old
    rule preferred the 20 nt template because it ranked by -abs(length).
    """
    short, close = ("short_20", 0.90, 100.0, 20), ("close_290", 0.90, 100.0, 290)
    assert nnsearch.pick([short, close], 300) == "close_290"
    # and symmetrically, for a short query the short template wins
    assert nnsearch.pick([short, close], 25) == "short_20"


def test_equal_length_difference_either_side():
    """|len - qlen| is a distance: 90 and 110 are equally far from 100."""
    below, above = ("b_90", 0.90, 100.0, 90), ("a_110", 0.90, 100.0, 110)
    # fully tied through step 3, so the id decides, and "a_110" sorts first
    assert nnsearch.pick([below, above], 100) == "a_110"
    assert nnsearch.pick([above, below], 100) == "a_110"


@pytest.mark.parametrize("order", [[A, B], [B, A]])
def test_id_breaks_a_total_tie_regardless_of_input_order(order):
    assert nnsearch.pick(order, 100) == "tmpl_A"


def test_farthest_mirrors_the_first_three_steps():
    near, far = ("near", 0.90, 100.0, 100), ("far", 0.10, 5.0, 100)
    assert nnsearch.pick([near, far], 100, worst=True) == "far"
    assert nnsearch.pick([near, far], 100) == "near"


def test_farthest_keeps_the_id_ascending_too():
    """Ties left after mirroring steps 1-3 break the same way in both
    directions, so neither depends on the candidate order."""
    assert nnsearch.pick([A, B], 100, worst=True) == "tmpl_A"
    assert nnsearch.pick([B, A], 100, worst=True) == "tmpl_A"


def test_empty_pool_is_none_not_an_exception():
    assert nnsearch.pick([], 100) is None
    assert nnsearch.pick([], 100, worst=True) is None


def test_search_one_uses_the_same_rule():
    """search_one must not have a second copy of the ordering."""
    templates = nnsearch.prepare_templates({
        "t_long": "ACGUACGUACGUACGUACGUACGUACGUACGU",
        "t_exact": "ACGUACGUACGU",
    })
    hits = nnsearch.search_one("ACGUACGUACGU", templates, top_k=2)
    assert hits[0].template_id == "t_exact"
    assert hits[0].identity == 1.0
    cands = [(h.template_id, h.identity, h.score, h.template_length) for h in hits]
    assert nnsearch.pick(cands, 12) == hits[0].template_id


def test_gapped_alignment_identity_counts_terminal_gaps():
    """A template twice the query's length cannot reach identity 1.0, because
    the denominator is the whole alignment including terminal gaps."""
    templates = nnsearch.prepare_templates({"t": "ACGUACGUACGUACGUACGUACGUACGUACGU"})
    (hit,) = nnsearch.search_one("ACGUACGUACGU", templates, top_k=1)
    assert hit.aln_columns == 32
    assert hit.identity == pytest.approx(12 / 32)


def test_ambiguous_residues_are_never_identical():
    templates = nnsearch.prepare_templates({"t": "NNNN"})
    (hit,) = nnsearch.search_one("NNNN", templates, top_k=1)
    assert hit.n_match == 0
