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
