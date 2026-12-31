"""Structure-transfer baselines (B1, B1f, B2, B3, B5).

The central baseline of RBA5 is **1-NN structure transfer**: take the single
training RNA whose sequence is most similar to the test RNA, align the two
globally, and carry the template's known base pairs across the alignment.  No
energy model, no learning, no structure of the test RNA is used.

The name is spelled out in full everywhere, because "nearest neighbour" also
names the thermodynamic energy model of RNA folding, which has nothing to do
with this.

Decisions, fixed before any result (``docs/analysis_plan.md`` §2):

* The neighbour is chosen on sequence alone.  Reference structures of test
  RNAs are never consulted during prediction or model selection.
* A template pair ``(i, j)`` is emitted only when *both* ends map to an
  aligned query position (insertions and deletions silently drop the pair).
* ``complementarity_filter=True`` (variant B1f, the pre-declared primary)
  additionally drops any transferred pair whose two query nucleotides are not
  one of AU/UA/GC/CG/GU/UG.
* One nucleotide can take only one partner.  Conflicts are resolved by a
  deterministic greedy pass: higher vote weight first, then shorter span, then
  position order.
"""
from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence

from .formats import RNA, CANONICAL
from .similarity import Alignment, Neighbour, align_global, rank_neighbours

Pair = tuple[int, int]


@dataclasses.dataclass(frozen=True)
class TransferResult:
    query_id: str
    pairs: frozenset[Pair]
    templates: tuple[str, ...]
    identity: float
    coverage: float
    n_template_pairs: int
    n_mapped: int
    n_dropped_unaligned: int
    n_dropped_noncanonical: int
    n_dropped_conflict: int


def transfer_pairs(
    query_seq: str,
    template: RNA,
    *,
    alignment: Alignment | None = None,
    complementarity_filter: bool = True,
) -> tuple[frozenset[Pair], dict[str, int]]:
    """Carry one template's pairs onto ``query_seq`` through a global alignment."""
    aln = alignment if alignment is not None else align_global(query_seq, template.seq)
    t2q = aln.template_to_query()
    mapped: list[Pair] = []
    dropped_unaligned = dropped_nc = 0
    for i, j in sorted(template.pairs):
        qi, qj = t2q.get(i), t2q.get(j)
        if qi is None or qj is None:
            dropped_unaligned += 1
            continue
        a, b = (qi, qj) if qi < qj else (qj, qi)
        if a == b:
            dropped_unaligned += 1
            continue
        if complementarity_filter and (query_seq[a - 1] + query_seq[b - 1]) not in CANONICAL:
            dropped_nc += 1
            continue
        mapped.append((a, b))
    resolved, n_conflict = resolve_conflicts([(p, 1.0) for p in mapped])
    stats = {
        "n_template_pairs": len(template.pairs),
        "n_mapped": len(resolved),
        "n_dropped_unaligned": dropped_unaligned,
        "n_dropped_noncanonical": dropped_nc,
        "n_dropped_conflict": n_conflict,
    }
    return resolved, stats


def resolve_conflicts(weighted: Sequence[tuple[Pair, float]]) -> tuple[frozenset[Pair], int]:
    """Greedy one-partner-per-nucleotide resolution.

    Order: higher weight, then shorter span, then ``(i, j)`` ascending.  The
    order is total, so the output does not depend on input order.
    """
    best: dict[Pair, float] = {}
    for p, w in weighted:
        best[p] = best.get(p, 0.0) + w
    ordered = sorted(best.items(), key=lambda kv: (-kv[1], kv[0][1] - kv[0][0], kv[0]))
    used: set[int] = set()
    kept: set[Pair] = set()
    dropped = 0
    for (i, j), _w in ordered:
        if i in used or j in used:
            dropped += 1
            continue
        kept.add((i, j))
        used.add(i)
        used.add(j)
    return frozenset(kept), dropped


def knn_transfer(
    query: RNA,
    templates: Mapping[str, RNA],
    *,
    k: int = 1,
    candidates: Sequence[str] | None = None,
    complementarity_filter: bool = True,
    weight_by_identity: bool = False,
    vote_threshold: float = 0.5,
    neighbours: Sequence[Neighbour] | None = None,
) -> TransferResult:
    """k-NN structure transfer.  ``k=1`` is baseline B1/B1f.

    With ``k > 1``, each of the k neighbours votes for its transferred pairs;
    a pair is kept when its vote share reaches ``vote_threshold`` (weighted by
    identity if asked), and conflicts are then resolved as above.
    """
    seqs = {kk: v.seq for kk, v in templates.items()}
    nbrs = list(neighbours) if neighbours is not None else rank_neighbours(
        query.seq, seqs, candidates=candidates, top_k=k
    )
    nbrs = nbrs[:k]
    if not nbrs:
        return TransferResult(query.rna_id, frozenset(), (), float("nan"), float("nan"), 0, 0, 0, 0, 0)

    votes: list[tuple[Pair, float]] = []
    agg = {"n_template_pairs": 0, "n_dropped_unaligned": 0, "n_dropped_noncanonical": 0}
    total_weight = 0.0
    for nb in nbrs:
        tmpl = templates[nb.template_id]
        pairs, st = transfer_pairs(query.seq, tmpl, complementarity_filter=complementarity_filter)
        w = nb.identity if weight_by_identity else 1.0
        total_weight += w
        for p in pairs:
            votes.append((p, w))
        for key in agg:
            agg[key] += st[key]

    if k > 1 and total_weight > 0:
        tally: dict[Pair, float] = {}
        for p, w in votes:
            tally[p] = tally.get(p, 0.0) + w
        votes = [(p, w) for p, w in tally.items() if w / total_weight >= vote_threshold]

    resolved, n_conflict = resolve_conflicts(votes)
    return TransferResult(
        query_id=query.rna_id,
        pairs=resolved,
        templates=tuple(nb.template_id for nb in nbrs),
        identity=nbrs[0].identity,
        coverage=nbrs[0].coverage,
        n_template_pairs=agg["n_template_pairs"],
        n_mapped=len(resolved),
        n_dropped_unaligned=agg["n_dropped_unaligned"],
        n_dropped_noncanonical=agg["n_dropped_noncanonical"],
        n_dropped_conflict=n_conflict,
    )


def retrieval_or_fold(
    transfer: TransferResult,
    fold_pairs: frozenset[Pair],
    *,
    threshold: float,
) -> tuple[frozenset[Pair], str]:
    """Baseline B3: transfer when the best neighbour is similar enough, else fold.

    ``threshold`` must have been chosen on a validation set only; it is passed
    in rather than derived here so that the choice is auditable.
    """
    if transfer.identity == transfer.identity and transfer.identity >= threshold:
        return transfer.pairs, "transfer"
    return fold_pairs, "rnafold"
