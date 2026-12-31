"""Base-pair scoring for RBA5.

Two scoring rules are implemented and never mixed:

``exact``
    A predicted pair counts as true positive only if the same pair ``(i, j)``
    is in the reference.  This is the default of :mod:`rba5` and the rule used
    for the base-pair set algebra of Phase 9.

``shift``
    A predicted pair ``(i, j)`` counts as a true positive if any of
    ``(i, j)``, ``(i±1, j)``, ``(i, j±1)`` is in the reference.  Several
    published evaluations (SPOT-RNA and its descendants) allow this
    one-nucleotide slippage.  Matching is a maximum bipartite matching so that
    one reference pair cannot absolve two predicted pairs.

Aggregation:

``macro``
    per-sequence F1, then the arithmetic mean over sequences.

``micro``
    pool TP/FP/FN over sequences, then one F1.

``family``
    per-sequence F1 averaged inside a family, then the mean over families.
"""
from __future__ import annotations

import dataclasses
import math
from collections.abc import Iterable, Mapping, Sequence

Pair = tuple[int, int]


@dataclasses.dataclass(frozen=True)
class Counts:
    tp: int
    fp: int
    fn: int
    tn: int = 0

    def __add__(self, other: "Counts") -> "Counts":
        return Counts(self.tp + other.tp, self.fp + other.fp, self.fn + other.fn, self.tn + other.tn)

    @property
    def precision(self) -> float:
        d = self.tp + self.fp
        return self.tp / d if d else float("nan")

    @property
    def recall(self) -> float:
        d = self.tp + self.fn
        return self.tp / d if d else float("nan")

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        if math.isnan(p) or math.isnan(r) or (p + r) == 0:
            return float("nan")
        return 2 * p * r / (p + r)

    @property
    def mcc(self) -> float:
        tp, fp, fn, tn = self.tp, self.fp, self.fn, self.tn
        num = tp * tn - fp * fn
        den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        return num / den if den else float("nan")


def _hopcroft_karp(adj: Mapping[int, Sequence[int]], n_left: int) -> int:
    """Size of a maximum bipartite matching (Hungarian augmenting paths)."""
    match_right: dict[int, int] = {}

    def try_assign(u: int, seen: set[int]) -> bool:
        for v in adj.get(u, ()):
            if v in seen:
                continue
            seen.add(v)
            if v not in match_right or try_assign(match_right[v], seen):
                match_right[v] = u
                return True
        return False

    total = 0
    for u in range(n_left):
        if try_assign(u, set()):
            total += 1
    return total


def count_pairs(
    pred: Iterable[Pair],
    ref: Iterable[Pair],
    *,
    rule: str = "exact",
    length: int | None = None,
) -> Counts:
    """Confusion counts between a predicted and a reference pair set."""
    pred_s, ref_s = set(pred), set(ref)
    if rule == "exact":
        tp = len(pred_s & ref_s)
    elif rule == "shift":
        pred_l = sorted(pred_s)
        ref_l = sorted(ref_s)
        ref_index = {p: k for k, p in enumerate(ref_l)}
        adj: dict[int, list[int]] = {}
        for a, (i, j) in enumerate(pred_l):
            cand = [(i, j), (i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)]
            adj[a] = [ref_index[c] for c in cand if c in ref_index]
        tp = _hopcroft_karp(adj, len(pred_l))
    else:
        raise ValueError(f"unknown scoring rule {rule!r}")
    fp = len(pred_s) - tp
    fn = len(ref_s) - tp
    tn = 0
    if length is not None:
        total = length * (length - 1) // 2
        tn = total - tp - fp - fn
    return Counts(tp, fp, fn, tn)


def score(pred: Iterable[Pair], ref: Iterable[Pair], *, rule: str = "exact", length: int | None = None) -> dict[str, float]:
    c = count_pairs(pred, ref, rule=rule, length=length)
    out = {"tp": c.tp, "fp": c.fp, "fn": c.fn, "precision": c.precision, "recall": c.recall, "f1": c.f1}
    if length is not None:
        out["mcc"] = c.mcc
    return out


def aggregate(per_seq: Sequence[Mapping[str, float]], *, how: str = "macro", family_key: str = "family") -> dict[str, float]:
    """Aggregate per-sequence score dicts.  ``per_seq`` rows need tp/fp/fn and f1."""
    if not per_seq:
        return {"n": 0, "f1": float("nan"), "precision": float("nan"), "recall": float("nan")}
    if how == "macro":
        vals = {k: [r[k] for r in per_seq if not math.isnan(r.get(k, float("nan")))] for k in ("f1", "precision", "recall")}
        return {"n": len(per_seq), **{k: (sum(v) / len(v) if v else float("nan")) for k, v in vals.items()}}
    if how == "micro":
        total = Counts(sum(int(r["tp"]) for r in per_seq), sum(int(r["fp"]) for r in per_seq), sum(int(r["fn"]) for r in per_seq))
        return {"n": len(per_seq), "f1": total.f1, "precision": total.precision, "recall": total.recall}
    if how == "family":
        fams: dict[str, list[Mapping[str, float]]] = {}
        for r in per_seq:
            fams.setdefault(str(r.get(family_key, "unknown")), []).append(r)
        per_fam = [aggregate(v, how="macro") for v in fams.values()]
        return {
            "n": len(per_seq),
            "n_family": len(fams),
            **{k: sum(f[k] for f in per_fam) / len(per_fam) for k in ("f1", "precision", "recall")},
        }
    raise ValueError(f"unknown aggregation {how!r}")
