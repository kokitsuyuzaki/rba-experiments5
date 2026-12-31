"""Exhaustive nearest-neighbour search over a training set.

Identity is computed from the Needleman-Wunsch traceback, exactly as
``docs/analysis_plan.md`` §2 defines it: identical columns over the full
alignment length, terminal gaps included.

parasail also offers ``nw_stats_*`` kernels that report an alignment length
without a traceback, but that field disagrees with the traceback whenever the
alignment contains leading gaps (for a 50 nt query against a 20 nt template it
reports 41 where the alignment is 50 columns long), so it is not used.  The
traceback kernel costs about 40 µs for a 134×134 pair against 31 µs for the
stats kernel, which makes the exact route the cheap one as well.

Ambiguous nucleotides are mapped to ``X`` in queries and ``Z`` in templates so
that two unknown residues are never scored as identical; parasail compares
alphabet indices, so distinct placeholder letters are required.
"""
from __future__ import annotations

import dataclasses
import functools
from collections.abc import Mapping

import parasail

from .similarity import (
    GAP_EXTEND,
    GAP_OPEN,
    MATCH,
    MISMATCH,
    SCORING_ALPHABET,
    mask_query,
    mask_template,
)

ALPHABET = SCORING_ALPHABET


@functools.lru_cache(maxsize=1)
def matrix():
    return parasail.matrix_create(ALPHABET, MATCH, MISMATCH)


@dataclasses.dataclass(frozen=True)
class Hit:
    template_id: str
    identity: float
    identity_semiglobal: float
    coverage: float
    score: int
    n_match: int
    aln_columns: int
    template_length: int
    rank: int = 0


def _measure(qa: str, ta: str) -> tuple[int, int, int, int]:
    """(identical columns, columns, identical in core, core columns)."""
    n_match = sum(1 for a, b in zip(qa, ta) if a == b and a in "ACGU")
    columns = len(qa)
    start, end = 0, columns
    while start < end and (qa[start] == "-" or ta[start] == "-"):
        start += 1
    while end > start and (qa[end - 1] == "-" or ta[end - 1] == "-"):
        end -= 1
    core = end - start
    core_match = sum(1 for a, b in zip(qa[start:end], ta[start:end]) if a == b and a in "ACGU")
    return n_match, columns, core_match, core


def search_one(
    query_seq: str,
    templates: list[tuple[str, str]],
    *,
    top_k: int = 20,
    query_masked: bool = False,
) -> list[Hit]:
    """Align one query against every template; return the ``top_k`` best hits.

    ``templates`` is a list of ``(id, masked_sequence)`` pairs sorted by id, so
    that ties resolve the same way on every run and in every process.
    """
    q = query_seq if query_masked else mask_query(query_seq)
    qlen = len(q)
    mat = matrix()
    hits: list[Hit] = []
    for tid, t in templates:
        res = parasail.nw_trace_scan_16(q, t, GAP_OPEN, GAP_EXTEND, mat)
        tb = res.traceback
        n_match, columns, core_match, core = _measure(tb.query, tb.ref)
        aligned = sum(1 for a, b in zip(tb.query, tb.ref) if a != "-" and b != "-")
        hits.append(
            Hit(
                template_id=tid,
                identity=n_match / columns if columns else float("nan"),
                identity_semiglobal=core_match / core if core else float("nan"),
                coverage=aligned / qlen if qlen else float("nan"),
                score=res.score,
                n_match=n_match,
                aln_columns=columns,
                template_length=len(t),
            )
        )
    hits.sort(key=lambda h: (-h.identity, -h.score, abs(h.template_length - qlen), h.template_id))
    return [dataclasses.replace(h, rank=i + 1) for i, h in enumerate(hits[:top_k])]


def prepare_templates(templates: Mapping[str, str]) -> list[tuple[str, str]]:
    """Mask and sort templates so that search order, and so ties, are fixed."""
    return [(k, mask_template(templates[k])) for k in sorted(templates)]
