"""Uncertainty for paired method comparisons.

Test RNAs are not independent: many share a family, and some benchmarks reuse
the same sequences.  Confidence intervals therefore resample **clusters**, not
sequences, which is the cluster bootstrap of Field and Welsh.  The cluster is
the Rfam family where it is known, and otherwise a single-linkage sequence
identity cluster built within the test set (``scripts/similarity/cluster_test_set.py``).

Only methods with per-sequence predictions can enter a paired comparison.  For
published aggregates without per-sequence values (Tier D) the difference is
reported as a point estimate with no interval, as the analysis plan requires.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np


def cluster_bootstrap_ci(
    values: Sequence[float],
    clusters: Sequence[str],
    *,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 20261231,
) -> tuple[float, float, float]:
    """(point estimate, lower, upper) for the mean, resampling whole clusters.

    Clusters are drawn with replacement; a resample of a cluster brings all of
    its members, so a family of 119 tRNAs counts once, not 119 times.  The
    mean of a resample is the ratio of summed cluster sums to summed cluster
    sizes, which lets the whole bootstrap run as two matrix products instead of
    a Python loop (10,000 replicates over 5,000 clusters in well under a
    second).
    """
    v = np.asarray(values, dtype=float)
    ok = ~np.isnan(v)
    v, cl = v[ok], np.asarray(clusters)[ok]
    if v.size == 0:
        return float("nan"), float("nan"), float("nan")
    point = float(v.mean())
    _uniq, inverse = np.unique(cl, return_inverse=True)
    n_cl = int(inverse.max()) + 1
    sums = np.bincount(inverse, weights=v, minlength=n_cl)
    sizes = np.bincount(inverse, minlength=n_cl).astype(float)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, n_cl, size=(n_boot, n_cl))
    boots = sums[pick].sum(axis=1) / sizes[pick].sum(axis=1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return point, float(lo), float(hi)


def cluster_bootstrap_statistic(
    values: Sequence[float],
    clusters: Sequence[str],
    statistic,
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 20270101,
) -> tuple[float, float, float]:
    """(point, lower, upper) for any statistic, resampling whole clusters.

    Amendment A-22.  :func:`cluster_bootstrap_ci` is a closed form for the
    mean and cannot be reused for the median, and the median is what some of
    the audited papers rank by: Zablocki et al.'s own notebooks sort methods
    on ``df.groupby(['LLM']).median()``.  Auditing a ranking means computing
    the statistic that produced it, in the point estimate and in every
    bootstrap replicate alike.

    This is the general, slow version: each replicate materialises the
    resampled values and calls ``statistic`` on them.  ``n_boot`` defaults
    lower than the mean's 10,000 for that reason; the median's interval is
    wide enough that the extra replicates would not change a conclusion.
    """
    v = np.asarray(values, dtype=float)
    ok = ~np.isnan(v)
    v, cl = v[ok], np.asarray(clusters)[ok]
    if v.size == 0:
        return float("nan"), float("nan"), float("nan")
    point = float(statistic(v))
    _uniq, inverse = np.unique(cl, return_inverse=True)
    n_cl = int(inverse.max()) + 1
    members = [np.flatnonzero(inverse == k) for k in range(n_cl)]
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        pick = rng.integers(0, n_cl, size=n_cl)
        idx = np.concatenate([members[k] for k in pick])
        boots[b] = statistic(v[idx])
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return point, float(lo), float(hi)


def paired_difference_of(
    a: Mapping[str, float],
    b: Mapping[str, float],
    clusters: Mapping[str, str],
    *,
    statistic: str = "mean",
    n_boot: int | None = None,
    alpha: float = 0.05,
    seed: int = 20270101,
) -> dict[str, float]:
    """``statistic(a) - statistic(b)`` with a cluster bootstrap interval.

    Amendment A-22.  Note what this is *not*: for ``statistic="median"`` it
    is the difference of two medians, not the median of the differences.
    Those are different quantities, and the first is the one a published
    table of per-method medians is ranked on, so it is the one that audits
    that table.  The pairing still matters --- both methods are evaluated on
    the same RNAs and resampled together --- but it enters through the
    resample, not through a per-RNA subtraction.

    For ``statistic="mean"`` the two coincide, and
    :func:`paired_difference` remains the faster route.
    """
    ids = sorted(set(a) & set(b))
    av = np.array([a[i] for i in ids], dtype=float)
    bv = np.array([b[i] for i in ids], dtype=float)
    cl = np.array([clusters.get(i, i) for i in ids])
    if statistic == "mean":
        fn, default_boot = np.mean, 10000
    elif statistic == "median":
        fn, default_boot = np.median, 2000
    else:  # pragma: no cover - guarded by the caller
        raise ValueError(f"unknown statistic {statistic!r}")
    n_boot = default_boot if n_boot is None else n_boot

    if av.size == 0:
        return {"n": 0, "n_cluster": 0, "statistic": statistic, "diff": float("nan"),
                "ci_low": float("nan"), "ci_high": float("nan"),
                "excludes_zero": False, "a": float("nan"), "b": float("nan")}

    _uniq, inverse = np.unique(cl, return_inverse=True)
    n_cl = int(inverse.max()) + 1
    members = [np.flatnonzero(inverse == k) for k in range(n_cl)]
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        pick = rng.integers(0, n_cl, size=n_cl)
        idx = np.concatenate([members[k] for k in pick])
        boots[i] = fn(av[idx]) - fn(bv[idx])
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    point = float(fn(av) - fn(bv))
    return {
        "n": len(ids),
        "n_cluster": n_cl,
        "statistic": statistic,
        "a": float(fn(av)),
        "b": float(fn(bv)),
        "diff": point,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "excludes_zero": bool(not math.isnan(lo) and (lo > 0 or hi < 0)),
    }


def cluster_bootstrap_ratio(
    numerator: Sequence[float],
    denominator: Sequence[float],
    clusters: Sequence[str],
    *,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 20261231,
) -> tuple[float, float, float]:
    """(point estimate, lower, upper) for a ratio of sums, resampling clusters.

    For a quantity like the recovery rate -- of the reference base pairs that
    structure transfer missed, the share the model found -- the right estimate
    pools over pairs rather than averaging per-sequence rates, because a
    sequence where transfer missed two pairs should not weigh as much as one
    where it missed two hundred.  Per-sequence numerators and denominators go
    in; the bootstrap resamples whole clusters and re-forms the ratio inside
    each replicate, so the interval carries the dependence between sequences of
    one family.

    A replicate whose denominator comes out zero is dropped rather than counted
    as zero; if every replicate is empty, the result is NA.
    """
    num = np.asarray(numerator, dtype=float)
    den = np.asarray(denominator, dtype=float)
    if num.shape != den.shape:
        raise ValueError("numerator and denominator must have the same length")
    ok = ~(np.isnan(num) | np.isnan(den))
    num, den, cl = num[ok], den[ok], np.asarray(clusters)[ok]
    if den.sum() == 0:
        return float("nan"), float("nan"), float("nan")
    point = float(num.sum() / den.sum())
    _uniq, inverse = np.unique(cl, return_inverse=True)
    n_cl = int(inverse.max()) + 1
    nsum = np.bincount(inverse, weights=num, minlength=n_cl)
    dsum = np.bincount(inverse, weights=den, minlength=n_cl)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, n_cl, size=(n_boot, n_cl))
    dd = dsum[pick].sum(axis=1)
    nn = nsum[pick].sum(axis=1)
    keep = dd > 0
    if not keep.any():
        return point, float("nan"), float("nan")
    boots = nn[keep] / dd[keep]
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return point, float(lo), float(hi)


def paired_difference(
    a: Mapping[str, float],
    b: Mapping[str, float],
    clusters: Mapping[str, str],
    *,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 20261231,
) -> dict[str, float]:
    """Mean per-sequence difference ``a - b`` with a cluster bootstrap interval.

    Returns the estimate, the interval, the number of sequences and clusters,
    and ``excludes_zero``: whether the interval supports a real difference, as
    distinct from a numerical difference in a rounded published table.
    """
    ids = sorted(set(a) & set(b))
    diffs = [a[i] - b[i] for i in ids]
    cl = [clusters.get(i, i) for i in ids]
    point, lo, hi = cluster_bootstrap_ci(diffs, cl, n_boot=n_boot, alpha=alpha, seed=seed)
    return {
        "n": len(ids),
        "n_cluster": len(set(cl)),
        "diff": point,
        "ci_low": lo,
        "ci_high": hi,
        "excludes_zero": bool(not math.isnan(lo) and (lo > 0 or hi < 0)),
        "wins": sum(1 for d in diffs if d > 0),
        "losses": sum(1 for d in diffs if d < 0),
        "ties": sum(1 for d in diffs if d == 0),
    }


def tie_within_rounding(x: float, y: float, decimals: int) -> bool:
    """Would these two values be indistinguishable at the published precision?

    A published table rounded to ``decimals`` places cannot resolve a
    difference below half of its last digit, so an apparent rank change inside
    that band is not evidence of a rank change.
    """
    return abs(x - y) <= 0.5 * 10 ** (-decimals)


def classify_flip(
    proposed: float,
    best_competitor: float,
    baseline: float,
    *,
    decimals: int = 3,
    supported: bool | None = None,
) -> str:
    """Label one comparison once the baseline is inserted.

    ``supported`` is the paired-bootstrap verdict for proposed vs baseline, or
    None when no per-sequence values exist.  Numerical flips and statistically
    supported flips are kept apart, as the plan requires.
    """
    if any(math.isnan(v) for v in (proposed, best_competitor, baseline)):
        return "not_assessable"
    if baseline > proposed and not tie_within_rounding(baseline, proposed, decimals):
        if supported is True:
            return "supported_flip"
        if supported is False:
            return "numeric_flip_unsupported"
        return "numeric_flip"
    if tie_within_rounding(baseline, proposed, decimals):
        return "tie_within_rounding"
    return "lead_retained"


def margins(proposed: float, best_competitor: float, baseline: float) -> dict[str, float]:
    """Original and audited margin, for a higher-is-better metric."""
    original = proposed - best_competitor
    audited = proposed - max(best_competitor, baseline)
    return {
        "original_margin": original,
        "audited_margin": audited,
        "margin_reduction": original - audited,
    }


def audit_comparison(
    proposed: float,
    competitors: "Mapping[str, float]",
    baseline: float,
    *,
    decimals: int = 3,
    supported: bool | None = None,
    supported_vs_leader: bool | None = None,
    proposed_name: str = "proposed method",
) -> dict:
    """Audit one published comparison once a new baseline is inserted.

    ``classify_flip`` answers only "did the baseline beat the proposed method",
    which conflates two different situations.  A paper whose method already sat
    third in its own table was not claiming to lead it, so a baseline passing
    that method overturns nothing; the same arithmetic in a table the method did
    lead is a real reversal.  MXfold2 on TS0 is the first case -- 0.575 against
    SPOT-RNA's 0.597 -- and must not be counted as the second.

    Each fact is therefore reported separately rather than folded into one
    label.  ``supported`` is the paired verdict for baseline vs proposed, and
    ``supported_vs_leader`` for baseline vs the published leader, which is
    usually unavailable because competitors rarely publish per-sequence values;
    None there means no statistical claim is made about the leader.
    """
    vals = {k: v for k, v in competitors.items() if not math.isnan(v)}
    if math.isnan(proposed) or math.isnan(baseline) or not vals:
        return {"verdict": "not_assessable", "proposed_was_top": None}

    leader = max(vals, key=lambda k: vals[k])
    leader_value = vals[leader]
    # "Top" includes a tie at the published precision: a table printed to three
    # decimals cannot distinguish 0.5751 from 0.5754.
    proposed_was_top = proposed > leader_value or tie_within_rounding(
        proposed, leader_value, decimals
    )
    best_published = max(leader_value, proposed)

    beats_proposed = baseline > proposed and not tie_within_rounding(baseline, proposed, decimals)
    beats_leader = baseline > best_published and not tie_within_rounding(
        baseline, best_published, decimals
    )

    ranked_before = sorted([*vals.values(), proposed], reverse=True)
    rank_before = ranked_before.index(proposed) + 1
    ranked_after = sorted([*vals.values(), proposed, baseline], reverse=True)
    rank_after = ranked_after.index(proposed) + 1

    if not beats_proposed:
        verdict = "tie_within_rounding" if tie_within_rounding(
            baseline, proposed, decimals
        ) else "lead_retained"
    elif not proposed_was_top:
        # The baseline passed the proposed method, but the proposed method was
        # not the table's leader, so the paper's own claim is untouched by it.
        verdict = ("baseline_beats_proposed_not_leader_supported" if supported
                   else "baseline_beats_proposed_not_leader")
    elif supported is True:
        verdict = "supported_flip"
    elif supported is False:
        verdict = "numeric_flip_unsupported"
    else:
        verdict = "numeric_flip"

    m = margins(proposed, leader_value, baseline)
    # Two different "leaders", kept apart because conflating them is exactly
    # the error this function exists to prevent.  best_competitor is the best
    # method OTHER than the proposed one, which is what a margin is measured
    # against.  published_leader is the method that actually topped the printed
    # table, the proposed method included -- for sincFold's TS0 table those are
    # REDfold and sincFold respectively, and only the second answers "whose
    # claim does the baseline overturn".
    table_leader = ((proposed_name, proposed) if proposed_was_top
                    else (leader, leader_value))
    return {
        "verdict": verdict,
        "best_competitor": leader,
        "best_competitor_value": leader_value,
        "published_leader": table_leader[0],
        "published_leader_value": table_leader[1],
        "proposed_was_top": proposed_was_top,
        "baseline_beats_proposed": beats_proposed,
        "baseline_beats_published_leader": beats_leader,
        "baseline_vs_leader_supported": supported_vs_leader,
        "proposed_rank_before": rank_before,
        "proposed_rank_after": rank_after,
        "rank_changed": rank_after != rank_before,
        **m,
    }
