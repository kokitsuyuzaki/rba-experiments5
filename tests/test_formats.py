"""Format conversion and coordinate-convention tests."""
from __future__ import annotations

import pytest

from rba5.formats import (
    RNA,
    dotbracket_to_pairs,
    has_pseudoknot,
    id_from_path,
    normalize_seq,
    pairs_to_dotbracket,
    pairs_to_table,
    pseudoknotted_pairs,
    read_bpseq,
    read_ct,
    read_fasta,
    table_to_pairs,
    write_bpseq,
    write_ct,
    write_fasta,
)

SEQ = "GGGAAACCCUUU"
DB = "((((....))))"


def test_dotbracket_roundtrip():
    pairs = dotbracket_to_pairs(DB)
    assert pairs == frozenset({(1, 12), (2, 11), (3, 10), (4, 9)})
    assert pairs_to_dotbracket(pairs, len(DB)) == DB


def test_dotbracket_is_one_based():
    # The opening bracket is at string index 0 but position 1.
    pairs = dotbracket_to_pairs("(.)")
    assert pairs == frozenset({(1, 3)})


def test_table_roundtrip():
    pairs = dotbracket_to_pairs(DB)
    table = pairs_to_table(pairs, len(DB))
    assert table[0] == 12 and table[11] == 1 and table[4] == 0
    assert table_to_pairs(table) == pairs


def test_pseudoknot_roundtrip():
    # A classic H-type pseudoknot: stems cross.
    pairs = frozenset({(1, 10), (2, 9), (5, 14), (6, 13)})
    assert has_pseudoknot(pairs)
    db = pairs_to_dotbracket(pairs, 16)
    assert set(db) & {"[", "]"}
    assert dotbracket_to_pairs(db) == pairs
    assert pseudoknotted_pairs(pairs) == pairs


def test_no_pseudoknot_in_nested():
    pairs = dotbracket_to_pairs(DB)
    assert not has_pseudoknot(pairs)
    assert pseudoknotted_pairs(pairs) == frozenset()


def test_bpseq_roundtrip(tmp_path):
    rna = RNA("demo", SEQ, dotbracket_to_pairs(DB))
    p = tmp_path / "demo.bpseq"
    write_bpseq(rna, p)
    back = read_bpseq(p)
    assert back.seq == rna.seq
    assert back.pairs == rna.pairs
    assert back.rna_id == "demo"
    # first data line must be 1-based with the partner index
    first = p.read_text().splitlines()[0].split()
    assert first[0] == "1" and first[2] == "12"


def test_ct_roundtrip(tmp_path):
    rna = RNA("demo", SEQ, dotbracket_to_pairs(DB))
    p = tmp_path / "demo.ct"
    write_ct(rna, p)
    back = read_ct(p)
    assert back.seq == rna.seq and back.pairs == rna.pairs


def test_fasta_roundtrip(tmp_path):
    p = tmp_path / "x.fasta"
    write_fasta([("a", "ACGT"), ("b", "UUUU")], p)
    recs = dict(read_fasta(p))
    assert recs == {"a": "ACGU", "b": "UUUU"}  # T normalised to U


def test_normalize_seq():
    assert normalize_seq("acgt") == "ACGU"
    assert normalize_seq("AC-GU.") == "ACGU"


def test_bpseq_rejects_asymmetric(tmp_path):
    p = tmp_path / "bad.bpseq"
    p.write_text("1 G 3\n2 A 0\n3 C 0\n")
    with pytest.raises(ValueError, match="asymmetric"):
        read_bpseq(p)


def test_rna_rejects_out_of_range():
    with pytest.raises(ValueError, match="out of range"):
        RNA("x", "ACGU", frozenset({(1, 9)}))


def test_rna_rejects_double_partner():
    with pytest.raises(ValueError, match="pairs with both"):
        RNA("x", "ACGUACGU", frozenset({(1, 5), (1, 6)}))


def test_id_from_path():
    assert id_from_path("/a/b/bpRNA_CRW_1.bpseq") == "bpRNA_CRW_1"


def test_gc_and_paired_fraction():
    rna = RNA("demo", SEQ, dotbracket_to_pairs(DB))
    assert rna.gc == pytest.approx(6 / 12)
    assert rna.paired_fraction() == pytest.approx(8 / 12)
