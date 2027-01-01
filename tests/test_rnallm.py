"""Tests for the published-benchmark audit machinery.

The expensive parts of round 4 are data loading and a scoring function copied
from somebody else's repository.  Neither can be tested against the real data
in a unit test, so these use small synthetic cases that pin the behaviour the
audit depends on:

* the copied ``f1_strict`` keeps the corner case that makes it *not* our own
  scorer, since mixing the two would silently change every number;
* the dot-bracket parser handles the bracket classes the repository declares,
  including the pseudoknot brackets that make format detection by first
  character wrong;
* the exact-match dictionary picks a template without consulting a reference
  structure;
* transfer from a template carrying base triples yields a prediction that
  still obeys one partner per nucleotide.
"""
from __future__ import annotations

import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from rba5 import nn_baseline as nb  # noqa: E402
from rba5.rnallm import dot2bp, f1_shift, f1_strict  # noqa: E402
from rba5.transfer import transfer_pairs  # noqa: E402


class TestF1Strict:
    def test_empty_against_empty_is_one(self):
        """The corner case that distinguishes their scorer from ours.

        MXfold2's scorer charges 0 when there is nothing to predict and
        nothing predicted; this one awards 1.0.  Every sinc-lab number in the
        audit depends on that, so it is pinned here.
        """
        assert f1_strict([], []) == (1.0, 1.0, 1.0)

    def test_empty_reference_against_a_prediction_is_zero(self):
        assert f1_strict([], [[1, 10]])[2] == 0.0

    def test_perfect_match(self):
        ref = [[1, 10], [2, 9]]
        assert f1_strict(ref, list(ref))[2] == pytest.approx(1.0)

    def test_half_recovered(self):
        recall, precision, f1 = f1_strict([[1, 10], [2, 9]], [[1, 10]])
        assert recall == pytest.approx(0.5)
        assert precision == pytest.approx(1.0)
        assert f1 == pytest.approx(2 / 3)

    def test_order_does_not_matter(self):
        a = f1_strict([[1, 10], [2, 9]], [[2, 9], [1, 10]])[2]
        assert a == pytest.approx(1.0)

    def test_shift_rule_is_more_forgiving_than_strict(self):
        ref, pred = [[1, 10]], [[1, 11]]
        assert f1_strict(ref, pred)[2] == 0.0
        assert f1_shift(ref, pred)[2] == pytest.approx(1.0)


class TestDotBracket:
    def test_round_brackets(self):
        assert dot2bp("((..))") == [[1, 6], [2, 5]]

    def test_pseudoknot_brackets_are_a_separate_class(self):
        # Square brackets pair among themselves, not with the round ones.
        assert dot2bp("(([[))]]") == [[1, 6], [2, 5], [3, 8], [4, 7]]

    def test_a_string_may_begin_with_a_square_bracket(self):
        """Why format detection must not look at the first character.

        IPknot writes pseudoknots with square brackets, so a perfectly good
        dot-bracket string can start with "[" and would be mistaken for a
        JSON pair list by a first-character test.
        """
        assert dot2bp("[[..]]") == [[1, 6], [2, 5]]

    def test_unbalanced_is_rejected_rather_than_guessed(self):
        assert dot2bp("((..)") is False

    def test_unknown_character_is_rejected(self):
        assert dot2bp("((..))X") is False


class TestExactDictionary:
    def test_smallest_id_wins_among_duplicate_sequences(self):
        """The tie-break must not consult a reference structure.

        Two training RNAs share a sequence and carry different structures.
        The dictionary has to choose without looking at either, so the rule
        is lexicographic on the identifier; picking the one that scores
        better would let the baseline see the answer.
        """
        seqs = {"zeta": "GGGAAACCC", "alpha": "GGGAAACCC", "mid": "AAAA"}
        pairs = {"zeta": [(1, 9)], "alpha": [(2, 8)], "mid": []}
        _templates, _tp, exact = nb.build_templates(seqs, pairs)
        assert exact["GGGAAACCC"] == "alpha"

    def test_absent_sequence_has_no_entry(self):
        seqs = {"a": "GGGG"}
        _t, _p, exact = nb.build_templates(seqs, {"a": []})
        assert exact.get("AAAA") is None


class TestTripleTemplate:
    def test_transfer_from_a_multiplet_template_obeys_one_partner(self):
        """171 of 203 PDB-RNA references contain base triples.

        A validated container cannot hold them, so the template type does not
        enforce the rule; the guarantee has to come from the transfer, whose
        conflict resolution is applied to the output.
        """
        tmpl = nb.Template(
            rna_id="t", seq="GGGAAACCCUUU",
            # position 3 pairs with both 9 and 12: a triple.
            pairs=frozenset({(3, 9), (3, 12), (2, 10)}),
        )
        pred, _stats = transfer_pairs("GGGAAACCCUUU", tmpl, complementarity_filter=False)
        used: list[int] = []
        for i, j in pred:
            used.extend((i, j))
        assert len(used) == len(set(used)), f"a nucleotide pairs twice in {pred}"

    def test_transfer_is_deterministic(self):
        tmpl = nb.Template(rna_id="t", seq="GGGAAACCC", pairs=frozenset({(1, 9), (2, 8)}))
        a, _ = transfer_pairs("GGGAAACCC", tmpl)
        b, _ = transfer_pairs("GGGAAACCC", tmpl)
        assert a == b
