"""Pairwise sequence similarity and nearest-neighbour search.

The primary similarity measure, fixed in ``docs/analysis_plan.md`` §2, is
**global alignment identity**:

    identity = (number of identical aligned columns) / (alignment length)

The denominator is the full Needleman-Wunsch alignment length, gap columns and
terminal gaps included, so a short sequence that matches a long one perfectly
over its own length does *not* score 1.0.  A semi-global variant that drops
terminal gap columns from the denominator is reported alongside as a secondary
measure.

Ambiguous nucleotides (anything outside ``ACGU``) never count as identical,
even against themselves, because a published ``N`` carries no evidence of
identity.  ``T`` has already been mapped to ``U`` by :func:`rba5.formats.normalize_seq`.

Scoring: match +1, mismatch -1, gap open 5, gap extend 1 (parasail's open cost
includes the first residue).
"""
from __future__ import annotations

import dataclasses
import functools
import shutil
import subprocess
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import parasail

ALPHABET = "ACGU"
MATCH, MISMATCH, GAP_OPEN, GAP_EXTEND = 1, -1, 5, 1

# Ambiguous nucleotides are replaced by a different placeholder letter on each
# side, so that parasail -- which compares alphabet indices, not characters --
# can never score two unknown residues as identical.  Both placeholders score
# MISMATCH against everything, including each other.
SCORING_ALPHABET = "ACGUXZ"
_QUERY_UNKNOWN, _TEMPLATE_UNKNOWN = "X", "Z"


@functools.lru_cache(maxsize=1)
def _matrix():
    return parasail.matrix_create(SCORING_ALPHABET, MATCH, MISMATCH)


def mask_query(seq: str) -> str:
    return "".join(c if c in ALPHABET else _QUERY_UNKNOWN for c in seq)


def mask_template(seq: str) -> str:
    return "".join(c if c in ALPHABET else _TEMPLATE_UNKNOWN for c in seq)


@dataclasses.dataclass(frozen=True)
class Alignment:
    """A global pairwise alignment between a query and a template."""

    query_aln: str
    template_aln: str
    score: int

    @property
    def length(self) -> int:
        return len(self.query_aln)

    @property
    def n_identical(self) -> int:
        return sum(
            1
            for a, b in zip(self.query_aln, self.template_aln)
            if a == b and a in ALPHABET
        )

    @property
    def identity(self) -> float:
        """Primary measure: identities over full alignment length."""
        return self.n_identical / self.length if self.length else float("nan")

    @property
    def identity_semiglobal(self) -> float:
        """Secondary measure: terminal gap columns excluded from the denominator."""
        start, end = 0, self.length
        while start < end and (self.query_aln[start] == "-" or self.template_aln[start] == "-"):
            start += 1
        while end > start and (self.query_aln[end - 1] == "-" or self.template_aln[end - 1] == "-"):
            end -= 1
        span = end - start
        if span <= 0:
            return float("nan")
        n = sum(
            1
            for a, b in zip(self.query_aln[start:end], self.template_aln[start:end])
            if a == b and a in ALPHABET
        )
        return n / span

    def coverage(self) -> float:
        """Fraction of query positions aligned to a template residue."""
        aligned = sum(1 for a, b in zip(self.query_aln, self.template_aln) if a != "-" and b != "-")
        qlen = sum(1 for a in self.query_aln if a != "-")
        return aligned / qlen if qlen else float("nan")

    def template_to_query(self) -> dict[int, int]:
        """1-based template position -> 1-based query position, aligned columns only."""
        mapping: dict[int, int] = {}
        qi = ti = 0
        for a, b in zip(self.query_aln, self.template_aln):
            if a != "-":
                qi += 1
            if b != "-":
                ti += 1
            if a != "-" and b != "-":
                mapping[ti] = qi
        return mapping


def align_global(query: str, template: str, *, masked: bool = False) -> Alignment:
    """Needleman-Wunsch alignment with traceback.

    Pass ``masked=True`` when the two sequences have already been through
    :func:`mask_query` / :func:`mask_template`.
    """
    q = query if masked else mask_query(query)
    t = template if masked else mask_template(template)
    res = parasail.nw_trace_scan_16(q, t, GAP_OPEN, GAP_EXTEND, _matrix())
    tb = res.traceback
    return Alignment(tb.query, tb.ref, res.score)


def identity(query: str, template: str) -> float:
    return align_global(query, template).identity


def score_only(query: str, template: str) -> int:
    """Alignment score without traceback: cheaper, used to rank candidates."""
    return parasail.nw_scan_16(query, template, GAP_OPEN, GAP_EXTEND, _matrix()).score


# --------------------------------------------------------------------------
# nearest-neighbour search
# --------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class Neighbour:
    template_id: str
    identity: float
    identity_semiglobal: float
    coverage: float
    score: int
    rank: int


def _tiebreak_key(n_id: str, ident: float, score: int, tlen: int, qlen: int):
    """Deterministic order: identity, then score, then |len diff|, then id."""
    return (-ident, -score, abs(tlen - qlen), n_id)


def rank_neighbours(
    query_seq: str,
    templates: Mapping[str, str],
    *,
    candidates: Iterable[str] | None = None,
    top_k: int = 10,
) -> list[Neighbour]:
    """Rank templates by global identity to ``query_seq``.

    ``candidates`` restricts the exhaustive alignment to a prefiltered subset
    (see :func:`mmseqs_prefilter`); with ``None`` every template is aligned.
    Ties are broken deterministically, so the result does not depend on dict
    ordering.
    """
    keys = list(candidates) if candidates is not None else list(templates)
    scored = []
    qlen = len(query_seq)
    for k in keys:
        t = templates[k]
        aln = align_global(query_seq, t)
        scored.append((k, aln))
    scored.sort(key=lambda kv: _tiebreak_key(kv[0], kv[1].identity, kv[1].score, len(templates[kv[0]]), qlen))
    out = []
    for rank, (k, aln) in enumerate(scored[:top_k], start=1):
        out.append(
            Neighbour(
                template_id=k,
                identity=aln.identity,
                identity_semiglobal=aln.identity_semiglobal,
                coverage=aln.coverage(),
                score=aln.score,
                rank=rank,
            )
        )
    return out


def mmseqs_prefilter(
    queries: Mapping[str, str],
    targets: Mapping[str, str],
    *,
    workdir: str | Path | None = None,
    sensitivity: float = 7.5,
    max_seqs: int = 2000,
    min_seq_id: float = 0.0,
    threads: int = 8,
) -> dict[str, list[str]]:
    """Candidate target ids per query, from ``mmseqs easy-search``.

    This only narrows the exhaustive alignment; recall of the prefilter against
    brute force is checked in ``tests/test_nn_search.py`` and, at scale, by
    ``scripts/checks/check_prefilter_recall.py``.  Queries with no hit come
    back with an empty list and must be handled by the caller (we fall back to
    brute force over all targets).
    """
    if shutil.which("mmseqs") is None:
        raise RuntimeError("mmseqs not on PATH")
    tmp = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="rba5_mmseqs_"))
    tmp.mkdir(parents=True, exist_ok=True)
    qf, tf, of = tmp / "q.fasta", tmp / "t.fasta", tmp / "hits.tsv"
    for path, recs in ((qf, queries), (tf, targets)):
        path.write_text("".join(f">{k}\n{v}\n" for k, v in recs.items()))
    cmd = [
        "mmseqs", "easy-search", str(qf), str(tf), str(of), str(tmp / "tmp"),
        "-s", str(sensitivity), "--max-seqs", str(max_seqs), "--min-seq-id", str(min_seq_id),
        "--search-type", "3", "--threads", str(threads),
        "--format-output", "query,target,fident,alnlen,bits",
        "-e", "1000", "-v", "1",
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    hits: dict[str, list[str]] = {q: [] for q in queries}
    seen: dict[str, set[str]] = {q: set() for q in queries}
    for line in of.read_text().splitlines():
        f = line.split("\t")
        if len(f) < 2:
            continue
        q, t = f[0], f[1]
        if t not in seen.setdefault(q, set()):
            seen[q].add(t)
            hits.setdefault(q, []).append(t)
    return hits
