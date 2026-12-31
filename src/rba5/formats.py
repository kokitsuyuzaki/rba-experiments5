"""Sequence and structure I/O for RBA5.

Conventions, fixed once and used everywhere:

* A sequence is an uppercase ``str`` over the RNA alphabet; ``T`` is mapped to
  ``U`` on read.  Any other letter is kept verbatim and treated as ambiguous.
* A structure is a ``frozenset`` of base pairs ``(i, j)`` with ``i < j`` and
  **1-based** positions, matching the bpseq and ct files the audited papers
  ship.  Internal array indices are 0-based; every conversion goes through
  :func:`pairs_to_table` / :func:`table_to_pairs`, never by hand.
* Pseudoknots are representable: a pair set has no nesting requirement.
  ``dot_bracket`` round-trips them through the bracket families ``()``,
  ``[]``, ``{}``, ``<>`` and falls back to an error if more are needed.
"""
from __future__ import annotations

import dataclasses
import pathlib
import re
from collections.abc import Iterable, Iterator

CANONICAL = frozenset({"AU", "UA", "GC", "CG", "GU", "UG"})
_BRACKETS = [("(", ")"), ("[", "]"), ("{", "}"), ("<", ">")]


@dataclasses.dataclass(frozen=True)
class RNA:
    """One RNA with a known or predicted structure."""

    rna_id: str
    seq: str
    pairs: frozenset[tuple[int, int]]
    source: str = ""

    def __post_init__(self) -> None:
        n = len(self.seq)
        for i, j in self.pairs:
            if not (1 <= i < j <= n):
                raise ValueError(f"{self.rna_id}: pair ({i},{j}) out of range for length {n}")
        partners: dict[int, int] = {}
        for i, j in self.pairs:
            for a, b in ((i, j), (j, i)):
                if a in partners and partners[a] != b:
                    raise ValueError(f"{self.rna_id}: position {a} pairs with both {partners[a]} and {b}")
                partners[a] = b

    @property
    def length(self) -> int:
        return len(self.seq)

    @property
    def gc(self) -> float:
        n = sum(c in "GC" for c in self.seq)
        return n / len(self.seq) if self.seq else float("nan")

    def paired_fraction(self) -> float:
        return (2 * len(self.pairs) / len(self.seq)) if self.seq else float("nan")


def normalize_seq(seq: str) -> str:
    return seq.upper().replace("T", "U").replace("-", "").replace(".", "")


def is_canonical(seq: str, i: int, j: int) -> bool:
    """Canonical (Watson-Crick or wobble) test for a 1-based pair."""
    if not (1 <= i <= len(seq) and 1 <= j <= len(seq)):
        return False
    return (seq[i - 1] + seq[j - 1]) in CANONICAL


# --------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------
def pairs_to_table(pairs: Iterable[tuple[int, int]], length: int) -> list[int]:
    """1-based partner table of length ``length`` (0 = unpaired), index 0-based."""
    table = [0] * length
    for i, j in pairs:
        table[i - 1] = j
        table[j - 1] = i
    return table


def table_to_pairs(table: Iterable[int]) -> frozenset[tuple[int, int]]:
    out = set()
    for idx, partner in enumerate(table):
        i = idx + 1
        if partner and partner > i:
            out.add((i, partner))
    return frozenset(out)


# --------------------------------------------------------------------------
# bpseq
# --------------------------------------------------------------------------
def read_bpseq(path: str | pathlib.Path, rna_id: str | None = None) -> RNA:
    path = pathlib.Path(path)
    seq_chars: list[str] = []
    raw: list[tuple[int, int]] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 3:
            continue
        try:
            idx = int(parts[0])
            partner = int(parts[2])
        except ValueError:
            continue
        if idx != len(seq_chars) + 1:
            raise ValueError(f"{path}: non-contiguous index {idx} at position {len(seq_chars) + 1}")
        seq_chars.append(parts[1])
        raw.append((idx, partner))
    seq = normalize_seq("".join(seq_chars))
    pairs = {(i, p) for i, p in raw if p > i}
    # Guard against one-sided annotations.
    table = {i: p for i, p in raw}
    for i, p in raw:
        if p and table.get(p) != i:
            raise ValueError(f"{path}: asymmetric pairing {i}->{p}")
    return RNA(rna_id or path.stem, seq, frozenset(pairs), source=str(path))


def write_bpseq(rna: RNA, path: str | pathlib.Path) -> None:
    table = pairs_to_table(rna.pairs, rna.length)
    lines = [f"{i + 1} {rna.seq[i]} {table[i]}" for i in range(rna.length)]
    pathlib.Path(path).write_text("\n".join(lines) + "\n")


# --------------------------------------------------------------------------
# ct
# --------------------------------------------------------------------------
def read_ct(path: str | pathlib.Path, rna_id: str | None = None) -> RNA:
    path = pathlib.Path(path)
    lines = [ln for ln in path.read_text().splitlines() if ln.strip()]
    header = lines[0].split()
    try:
        n = int(header[0])
    except ValueError as exc:
        raise ValueError(f"{path}: first ct field is not a length") from exc
    name = rna_id or (" ".join(header[1:]) if len(header) > 1 else path.stem)
    seq_chars, pairs = [], set()
    for ln in lines[1 : 1 + n]:
        f = ln.split()
        idx, base, partner = int(f[0]), f[1], int(f[4])
        if idx != len(seq_chars) + 1:
            raise ValueError(f"{path}: non-contiguous ct index {idx}")
        seq_chars.append(base)
        if partner > idx:
            pairs.add((idx, partner))
    return RNA(name, normalize_seq("".join(seq_chars)), frozenset(pairs), source=str(path))


def write_ct(rna: RNA, path: str | pathlib.Path) -> None:
    table = pairs_to_table(rna.pairs, rna.length)
    out = [f"{rna.length}\t{rna.rna_id}"]
    for i in range(rna.length):
        out.append(f"{i + 1}\t{rna.seq[i]}\t{i}\t{i + 2}\t{table[i]}\t{i + 1}")
    pathlib.Path(path).write_text("\n".join(out) + "\n")


# --------------------------------------------------------------------------
# dot-bracket
# --------------------------------------------------------------------------
def pairs_to_dotbracket(pairs: Iterable[tuple[int, int]], length: int) -> str:
    """Greedy assignment of pairs to bracket families; pseudoknots supported."""
    remaining = sorted(pairs)
    out = ["."] * length
    for open_c, close_c in _BRACKETS:
        if not remaining:
            break
        placed, kept = [], []
        for i, j in remaining:
            if any(p < i < q < j or i < p < j < q for p, q in placed):
                kept.append((i, j))
            else:
                placed.append((i, j))
        for i, j in placed:
            out[i - 1], out[j - 1] = open_c, close_c
        remaining = kept
    if remaining:
        raise ValueError(f"structure needs more than {len(_BRACKETS)} bracket families")
    return "".join(out)


def dotbracket_to_pairs(db: str) -> frozenset[tuple[int, int]]:
    stacks: dict[str, list[int]] = {o: [] for o, _ in _BRACKETS}
    closing = {c: o for o, c in _BRACKETS}
    pairs = set()
    for idx, ch in enumerate(db, start=1):
        if ch in stacks:
            stacks[ch].append(idx)
        elif ch in closing:
            o = closing[ch]
            if not stacks[o]:
                raise ValueError(f"unbalanced '{ch}' at position {idx}")
            pairs.add((stacks[o].pop(), idx))
        elif ch not in ".:-_,~":
            raise ValueError(f"unexpected dot-bracket character {ch!r} at {idx}")
    for o, st in stacks.items():
        if st:
            raise ValueError(f"unbalanced '{o}' at {st}")
    return frozenset(pairs)


# --------------------------------------------------------------------------
# fasta
# --------------------------------------------------------------------------
def read_fasta(path: str | pathlib.Path) -> Iterator[tuple[str, str]]:
    name, buf = None, []
    for line in pathlib.Path(path).read_text().splitlines():
        if line.startswith(">"):
            if name is not None:
                yield name, normalize_seq("".join(buf))
            name, buf = line[1:].strip(), []
        else:
            buf.append(line.strip())
    if name is not None:
        yield name, normalize_seq("".join(buf))


def write_fasta(records: Iterable[tuple[str, str]], path: str | pathlib.Path, width: int = 0) -> None:
    out = []
    for name, seq in records:
        out.append(f">{name}")
        if width:
            out += [seq[i : i + width] for i in range(0, len(seq), width)]
        else:
            out.append(seq)
    pathlib.Path(path).write_text("\n".join(out) + "\n")


# --------------------------------------------------------------------------
# structural annotation helpers
# --------------------------------------------------------------------------
def has_pseudoknot(pairs: Iterable[tuple[int, int]]) -> bool:
    plist = sorted(pairs)
    for a in range(len(plist)):
        i, j = plist[a]
        for b in range(a + 1, len(plist)):
            p, q = plist[b]
            if i < p < j < q:
                return True
    return False


def pseudoknotted_pairs(pairs: Iterable[tuple[int, int]]) -> frozenset[tuple[int, int]]:
    """Pairs that cross at least one other pair."""
    plist = sorted(pairs)
    out = set()
    for i, j in plist:
        for p, q in plist:
            if i < p < j < q or p < i < q < j:
                out.add((i, j))
                break
    return frozenset(out)


_ID_CLEAN = re.compile(r"\.bpseq$|\.ct$|\.dbn$")


def id_from_path(path: str | pathlib.Path) -> str:
    return _ID_CLEAN.sub("", pathlib.Path(path).name)
