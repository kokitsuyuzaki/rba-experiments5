"""Our replica of MXfold2's scorer must agree with the authors' own script.

The authors' ``compbpseq.py`` is vendored into the scratch area by
``scripts/audits/A01_MXfold2/fetch_reference_scorer.sh``; when it is not
present the cross-check is skipped rather than silently passing, and the skip
is reported in ``docs/audits/A01_MXfold2/notes.md``.
"""
from __future__ import annotations

import importlib.util
import math
import pathlib
import random
import sys
import types

import pytest

from rba5.compat import accuracy, aggregate_mxfold2, compare_bpseq, pairs_to_mxfold2_table, score_mxfold2
from rba5.formats import dotbracket_to_pairs
from rba5.scoring import count_pairs

VENDORED = pathlib.Path("/data/rba5/vendor/mxfold2/compbpseq.py")


def _load_authors_module():
    if not VENDORED.exists():
        pytest.skip(f"authors' compbpseq.py not vendored at {VENDORED}")
    if "torch" not in sys.modules:
        try:
            import torch  # noqa: F401
        except ImportError:
            # compbpseq imports torch only for a tensor branch we do not use.
            stub = types.ModuleType("torch")
            stub.Tensor = type("Tensor", (), {})
            sys.modules["torch"] = stub
    spec = importlib.util.spec_from_file_location("authors_compbpseq", VENDORED)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _random_structure(rng: random.Random, length: int) -> frozenset[tuple[int, int]]:
    positions = list(range(1, length + 1))
    rng.shuffle(positions)
    pairs = set()
    used = set()
    for _ in range(length // 3):
        if len(positions) < 2:
            break
        i, j = positions.pop(), positions.pop()
        if i == j or i in used or j in used:
            continue
        if abs(i - j) < 4:
            continue
        pairs.add((min(i, j), max(i, j)))
        used.update({i, j})
    return frozenset(pairs)


def test_table_has_dummy_zero_element():
    table = pairs_to_mxfold2_table({(1, 10)}, 10)
    assert len(table) == 11
    assert table[0] == 0 and table[1] == 10 and table[10] == 1


def test_mismatched_partner_counts_as_fp_and_fn():
    # position 1 is paired in both, but to different partners
    ref = pairs_to_mxfold2_table({(1, 10)}, 12)
    pred = pairs_to_mxfold2_table({(1, 9)}, 12)
    tp, _tn, fp, fn = compare_bpseq(ref, pred)
    assert (tp, fp, fn) == (0, 1, 1)


def test_undefined_values_become_zero_not_nan():
    s = score_mxfold2(set(), set(), 50)
    assert s["ppv"] == 0.0 and s["sen"] == 0.0 and s["f"] == 0.0
    # our house scorer, by contrast, calls this undefined
    assert math.isnan(count_pairs(set(), set()).f1)


def test_aggregate_is_mean_of_per_sequence_f():
    # Two sequences, each lopsided in the opposite direction.
    rows = [
        {"ppv": 1.0, "sen": 0.2, "f": 2 * 1.0 * 0.2 / 1.2, "mcc": 0.0},
        {"ppv": 0.2, "sen": 1.0, "f": 2 * 0.2 * 1.0 / 1.2, "mcc": 0.0},
    ]
    agg = aggregate_mxfold2(rows)
    assert agg["f"] == pytest.approx(2 * 0.2 / 1.2)
    # and that is not the harmonic mean of the mean PPV and the mean SEN,
    # which is how a reader might otherwise try to reconstruct the table
    harmonic = 2 * agg["ppv"] * agg["sen"] / (agg["ppv"] + agg["sen"])
    assert harmonic == pytest.approx(0.6)
    assert abs(agg["f"] - harmonic) > 0.2


def test_exact_match_agrees_with_house_scorer_on_tp():
    ref = dotbracket_to_pairs("((((....))))")
    pred = dotbracket_to_pairs(".(((....))).")
    mine = score_mxfold2(pred, ref, 12)
    house = count_pairs(pred, ref, rule="exact")
    assert mine["tp"] == house.tp
    assert mine["fn"] == house.fn
    assert mine["fp"] == house.fp


def test_matches_authors_implementation_on_random_structures():
    authors = _load_authors_module()
    rng = random.Random(7)
    for _ in range(200):
        n = rng.randint(20, 120)
        ref_pairs = _random_structure(rng, n)
        pred_pairs = _random_structure(rng, n)
        ref = pairs_to_mxfold2_table(ref_pairs, n)
        pred = pairs_to_mxfold2_table(pred_pairs, n)
        assert compare_bpseq(ref, pred) == authors.compare_bpseq(ref, pred)
        mine = accuracy(*compare_bpseq(ref, pred))
        theirs = authors.accuracy(*authors.compare_bpseq(ref, pred))
        for a, b in zip(mine, theirs):
            assert a == pytest.approx(b)
