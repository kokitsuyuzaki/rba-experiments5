"""The published scoring rules, and where they disagree.

The relaxed rule is reimplemented over pair sets because RiNALMo's version
works on a dense contact matrix, which a 4,381 nt RNA cannot afford.  These
tests check the reimplementation against RiNALMo's own matrix formulation on
random structures, and pin the cases where the four rules differ -- those
differences are what makes two papers' "F1" incomparable.
"""
from __future__ import annotations

import importlib.util
import pathlib
import random

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location(
    "scoring_rules",
    pathlib.Path(__file__).resolve().parents[1] / "scripts" / "audit" / "scoring_rules.py",
)
sr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sr)


def _relax_ss_reference(ss_mat: np.ndarray) -> np.ndarray:
    """RiNALMo's _relax_ss, copied verbatim from rinalmo/utils/sec_struct.py."""
    ss_mat = np.pad(ss_mat, ((1, 1), (1, 1)), mode="constant")
    relax_pairs = (
        np.roll(ss_mat, shift=1, axis=-1) + np.roll(ss_mat, shift=-1, axis=-1)
        + np.roll(ss_mat, shift=1, axis=-2) + np.roll(ss_mat, shift=-1, axis=-2)
    )
    relaxed_ss = ss_mat + relax_pairs
    relaxed_ss = relaxed_ss[..., 1:-1, 1:-1]
    return np.clip(relaxed_ss, 0, 1)


def _matrix(pairs, n):
    m = np.zeros((n, n), dtype=int)
    for i, j in pairs:
        m[i - 1, j - 1] = 1
        m[j - 1, i - 1] = 1
    return m


def _f1_matrix(ref_pairs, pred_pairs, n):
    """RiNALMo's ss_f1 with allow_flexible_pairings=True, over matrices."""
    from sklearn.metrics import precision_score, recall_score
    target, pred = _matrix(ref_pairs, n), _matrix(pred_pairs, n)
    idx = np.triu_indices(n, k=1)
    rec = recall_score(target[idx], _relax_ss_reference(pred)[idx], zero_division=0.0)
    prec = precision_score(_relax_ss_reference(target)[idx], pred[idx], zero_division=0.0)
    if prec + rec < 1e-5:
        return 0.0
    return 2 * prec * rec / (prec + rec)


@pytest.mark.parametrize("seed", range(25))
def test_relaxed_matches_rinalmos_matrix_version(seed):
    rng = random.Random(seed)
    n = rng.randint(12, 45)
    def draw():
        out = set()
        for _ in range(rng.randint(0, 8)):
            i = rng.randint(1, n - 4)
            j = rng.randint(i + 3, n)
            if all(i not in p and j not in p for p in out):
                out.add((i, j))
        return out
    ref, pred = draw(), draw()
    if not ref and not pred:
        pytest.skip("both empty: covered separately")
    assert sr.score_relaxed(pred, ref) == pytest.approx(
        _f1_matrix(ref, pred, n), abs=1e-9)


def test_rules_agree_on_a_plain_case():
    ref = {(1, 20), (2, 19), (3, 18)}
    pred = {(1, 20), (2, 19)}
    exact = sr.score_exact(pred, ref)
    assert exact == pytest.approx(2 * (1.0 * (2 / 3)) / (1.0 + 2 / 3))
    assert sr.score_f1_strict(pred, ref) == exact
    assert sr.score_mxfold2(pred, ref) == exact


def test_empty_against_empty_is_where_sincfold_differs():
    """The case that made rescoring our baselines with their function
    necessary rather than optional."""
    assert sr.score_exact(set(), set()) == 0.0
    assert sr.score_mxfold2(set(), set()) == 0.0
    assert sr.score_f1_strict(set(), set()) == 1.0


def test_a_one_off_pair_is_wrong_exactly_and_right_relaxed():
    """The case that makes RiNALMo's numbers incomparable with MXfold2's."""
    ref, pred = {(10, 40)}, {(10, 41)}
    assert sr.score_exact(pred, ref) == 0.0
    assert sr.score_relaxed(pred, ref) == 1.0


def test_relaxation_is_bounded_by_one_position():
    ref, pred = {(10, 40)}, {(10, 42)}
    assert sr.score_relaxed(pred, ref) == 0.0


def test_relaxed_never_scores_below_exact():
    rng = random.Random(7)
    for _ in range(200):
        n = rng.randint(30, 60)
        ref = {(i, i + rng.randint(4, 9)) for i in rng.sample(range(1, n - 10), 3)}
        pred = {(i, i + rng.randint(4, 9)) for i in rng.sample(range(1, n - 10), 3)}
        assert sr.score_relaxed(pred, ref) >= sr.score_exact(pred, ref) - 1e-12


def test_empty_prediction_scores_zero_not_nan():
    assert sr.score_exact(set(), {(1, 10)}) == 0.0
    assert sr.score_relaxed(set(), {(1, 10)}) == 0.0
    assert sr.score_f1_strict(set(), {(1, 10)}) == 0.0
