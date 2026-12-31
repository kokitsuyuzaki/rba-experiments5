"""Structure-transfer tests, including the identity guarantee.

The guarantee the analysis plan asks for: if the test sequence is present in
the training set *verbatim* with the same reference structure, 1-NN structure
transfer without the complementarity filter must score F1 = 1.
"""
from __future__ import annotations

import random

import pytest

from rba5.formats import RNA, dotbracket_to_pairs
from rba5.fold import length_matched_transfer, permute_labels, random_template_transfer, rnafold
from rba5.scoring import score
from rba5.similarity import align_global, rank_neighbours
from rba5.transfer import knn_transfer, resolve_conflicts, retrieval_or_fold, transfer_pairs

SEQ = "GGGGAAAACCCC"
DB = "((((....))))"
PAIRS = dotbracket_to_pairs(DB)


def _rna(i, seq, db):
    return RNA(i, seq, dotbracket_to_pairs(db))


def test_exact_duplicate_gives_f1_one():
    template = _rna("t", SEQ, DB)
    query = _rna("q", SEQ, DB)
    pairs, stats = transfer_pairs(query.seq, template, complementarity_filter=False)
    assert pairs == query.pairs
    assert score(pairs, query.pairs)["f1"] == pytest.approx(1.0)
    assert stats["n_dropped_unaligned"] == 0


def test_exact_duplicate_through_knn_search():
    templates = {
        "t": _rna("t", SEQ, DB),
        "other": _rna("other", "AAAAAAAAAAAA", "............"),
    }
    query = _rna("q", SEQ, DB)
    res = knn_transfer(query, templates, k=1, complementarity_filter=False)
    assert res.templates == ("t",)
    assert res.identity == pytest.approx(1.0)
    assert score(res.pairs, query.pairs)["f1"] == pytest.approx(1.0)


def test_deletion_in_query_drops_the_affected_pair():
    # Template pairs 1-12; query lacks the first nucleotide, so that pair has
    # no counterpart and must be dropped rather than shifted.
    template = _rna("t", SEQ, DB)
    query_seq = SEQ[1:]
    pairs, stats = transfer_pairs(query_seq, template, complementarity_filter=False)
    assert stats["n_dropped_unaligned"] >= 1
    # Surviving pairs must still be inside the query
    assert all(1 <= i < j <= len(query_seq) for i, j in pairs)


def test_insertion_in_query_shifts_coordinates():
    template = _rna("t", SEQ, DB)
    query_seq = "AA" + SEQ  # two inserted nucleotides at the 5' end
    pairs, _ = transfer_pairs(query_seq, template, complementarity_filter=False)
    # every template pair should now sit two positions further along
    assert pairs == frozenset({(i + 2, j + 2) for i, j in PAIRS})


def test_complementarity_filter_removes_noncanonical_transfers():
    template = _rna("t", SEQ, DB)
    # Replace the closing C-run with A so transferred pairs become G-A
    query_seq = "GGGGAAAAAAAA"
    with_filter, st_f = transfer_pairs(query_seq, template, complementarity_filter=True)
    without, st_n = transfer_pairs(query_seq, template, complementarity_filter=False)
    assert len(with_filter) < len(without)
    assert st_f["n_dropped_noncanonical"] > 0
    assert st_n["n_dropped_noncanonical"] == 0
    for i, j in with_filter:
        assert (query_seq[i - 1] + query_seq[j - 1]) in {"AU", "UA", "GC", "CG", "GU", "UG"}


def test_one_partner_per_nucleotide():
    resolved, dropped = resolve_conflicts([((1, 10), 1.0), ((1, 9), 1.0), ((2, 8), 1.0)])
    used = [x for p in resolved for x in p]
    assert len(used) == len(set(used))
    assert dropped == 1


def test_conflict_resolution_is_deterministic_and_weight_ordered():
    a = resolve_conflicts([((1, 10), 0.4), ((1, 9), 0.9)])[0]
    b = resolve_conflicts([((1, 9), 0.9), ((1, 10), 0.4)])[0]
    assert a == b == frozenset({(1, 9)})


def test_knn_vote_threshold():
    # Two templates agree on one pair, disagree on another.
    t1 = _rna("t1", SEQ, "((((....))))")
    t2 = _rna("t2", SEQ, ".(((....))).")  # outermost pair absent
    templates = {"t1": t1, "t2": t2}
    query = _rna("q", SEQ, DB)
    res = knn_transfer(query, templates, k=2, complementarity_filter=False, vote_threshold=1.0)
    # with unanimity required, only pairs present in both survive
    assert res.pairs <= (t1.pairs & t2.pairs)


def test_tie_breaking_is_deterministic():
    # Two identical templates: the lexicographically smaller id must win, both
    # times, whatever the dict order.
    templates = {"b_t": _rna("b_t", SEQ, DB), "a_t": _rna("a_t", SEQ, DB)}
    first = knn_transfer(_rna("q", SEQ, DB), templates, k=1).templates
    templates2 = {"a_t": templates["a_t"], "b_t": templates["b_t"]}
    second = knn_transfer(_rna("q", SEQ, DB), templates2, k=1).templates
    assert first == second == ("a_t",)


def test_rank_neighbours_orders_by_identity():
    templates = {"close": SEQ, "far": "AAAAAAAAAAAA", "mid": "GGGGAAAACCAA"}
    ranked = rank_neighbours(SEQ, templates, top_k=3)
    assert ranked[0].template_id == "close"
    assert ranked[0].identity == pytest.approx(1.0)
    assert ranked[0].identity >= ranked[1].identity >= ranked[2].identity
    assert [n.rank for n in ranked] == [1, 2, 3]


def test_identity_denominator_counts_terminal_gaps():
    # A 6-mer that matches the first half of a 12-mer exactly: global identity
    # must be about 0.5, while the semiglobal variant is 1.0.
    aln = align_global(SEQ[:6], SEQ)
    assert aln.identity == pytest.approx(0.5)
    assert aln.identity_semiglobal == pytest.approx(1.0)


def test_ambiguous_nucleotides_are_not_identities():
    aln = align_global("NNNN", "NNNN")
    assert aln.n_identical == 0
    assert aln.identity == 0.0


def test_retrieval_or_fold_switches_on_threshold():
    templates = {"t": _rna("t", SEQ, DB)}
    query = _rna("q", "GGGGAAAACCCC", DB)
    res = knn_transfer(query, templates, k=1)
    fold_pairs, _ = rnafold(query.seq)
    kept, which = retrieval_or_fold(res, fold_pairs, threshold=0.5)
    assert which == "transfer" and kept == res.pairs
    kept2, which2 = retrieval_or_fold(res, fold_pairs, threshold=1.01)
    assert which2 == "rnafold" and kept2 == fold_pairs


def test_negative_controls_are_reproducible():
    templates = {f"t{i}": _rna(f"t{i}", SEQ, DB) for i in range(5)}
    query = _rna("q", SEQ, DB)
    a = random_template_transfer(query, templates, rng=random.Random(0))[1]
    b = random_template_transfer(query, templates, rng=random.Random(0))[1]
    assert a == b


def test_length_matched_control_picks_similar_length():
    templates = {
        "short": _rna("short", "GGGGCCCC", "(((())))"),
        "same": _rna("same", SEQ, DB),
    }
    query = _rna("q", SEQ, DB)
    _, pick = length_matched_transfer(query, templates, rng=random.Random(1), tolerance=0.1)
    assert pick == "same"


def test_permute_labels_avoids_fixed_points():
    ids = [f"t{i}" for i in range(6)]
    perm = permute_labels(ids, rng=random.Random(3))
    assert set(perm) == set(ids)
    assert sum(1 for k, v in perm.items() if k == v) == 0


def test_permute_labels_within_groups_stays_in_group():
    ids = ["a1", "a2", "b1", "b2"]
    groups = {"a1": "a", "a2": "a", "b1": "b", "b2": "b"}
    perm = permute_labels(ids, rng=random.Random(0), groups=groups)
    for k, v in perm.items():
        assert groups[k] == groups[v]


def test_rnafold_runs_and_returns_pairs():
    pairs, mfe = rnafold("GGGGAAAACCCC")
    assert mfe < 0
    assert all(1 <= i < j <= 12 for i, j in pairs)
