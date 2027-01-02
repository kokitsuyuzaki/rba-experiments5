#!/usr/bin/env python
"""Where, in sequence identity, does a model overtake 1-NN structure transfer?

Round 5 §8.  For each test RNA, dF1 = F1(model) - F1(B1f) against the
maximum identity between that RNA and the paper's training set.  A smooth
fit of dF1 on identity crosses zero where the two approaches are equal: above
it the copy wins, below it the model wins.

Three things this deliberately does not do.

It does not assume a crossing exists.  When the fitted curve keeps one sign
over the whole observed range the answer reported is "no crossing in range",
with the range, and no number is invented for it.

It does not assume 0.70.  The threshold is estimated per paper and per
evaluation set, because it is a property of a training set's coverage and a
model's behaviour, not a constant of RNA.

It does not pool papers.  Each setting is fitted alone; a crossing estimated
on one benchmark is not evidence about another (A-19).

The smoother is LOWESS, and the interval comes from resampling Rfam families
with replacement --- the same clustering used everywhere else in this audit,
because neighbouring RNAs of one family are not independent observations.

Usage::

    python scripts/audit/crossover.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from rba5 import rnallm  # noqa: E402

PRED = ROOT / "results" / "predictions" / "rnallm"
OUT = ROOT / "results" / "tables" / "crossover"

PUBLISHED = {
    "sincfold_ArchiveII_seqwise":
        (ROOT / "results" / "tables" / "sincfold" /
         "per_sequence_sincfold_ArchiveII_seqwise.tsv",
         ["sincFold", "UFold", "MXfold2", "REDfold", "RNAfold"]),
    "RNAstralign_kfold":
        (ROOT / "results" / "tables" / "sincfold" /
         "per_sequence_sincfold_RNAstralign.tsv",
         ["sincFold", "UFold", "MXfold2", "RNAfold"]),
}

GRID = np.linspace(0.30, 1.00, 71)


def fit_curve(x, y, frac=0.4):
    from statsmodels.nonparametric.smoothers_lowess import lowess
    if len(x) < 20:
        return None
    sm = lowess(y, x, frac=frac, xvals=GRID, return_sorted=False)
    return sm


def crossing(grid, curve, lo, hi):
    """Where the curve changes sign inside the observed identity range.

    Returns the identity at the last sign change, or ``None``.  The last
    rather than the first because dF1 is expected to rise with identity; a
    curve that wobbles near zero at the low end should not be read as a
    crossing there.
    """
    inside = (grid >= lo) & (grid <= hi)
    g, c = grid[inside], curve[inside]
    ok = ~np.isnan(c)
    g, c = g[ok], c[ok]
    if len(g) < 3 or np.all(c > 0) or np.all(c < 0):
        return None
    sign = np.sign(c)
    idx = np.where(np.diff(sign) != 0)[0]
    if len(idx) == 0:
        return None
    i = idx[-1]
    x0, x1, y0, y1 = g[i], g[i + 1], c[i], c[i + 1]
    return float(x0 - y0 * (x1 - x0) / (y1 - y0)) if y1 != y0 else float(x0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", nargs="*", default=list(PUBLISHED))
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20270105)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    rows, curves = [], []
    for setting in args.settings:
        path, methods = PUBLISHED[setting]
        if not path.exists():
            print(f"{setting}: {path.name} absent, skipping")
            continue
        frames = []
        for fold in rnallm.SETTINGS[setting]["folds"]:
            tag = setting + ("" if fold is None else f"_{fold}")
            p = PRED / f"{tag}.tsv.gz"
            if p.exists():
                frames.append(pd.read_csv(p, sep="\t"))
        d = pd.concat(frames, ignore_index=True)
        b1f = d[d.method == "B1f"].set_index("rna_id")
        ps = pd.read_csv(path, sep="\t")

        print(f"\n=== {setting} ===")
        for method in methods:
            g = ps[ps.method == method].set_index("rna_id")
            ids = sorted(set(g.index) & set(b1f.index))
            if len(ids) < 50:
                continue
            x = b1f.nn_identity.loc[ids].to_numpy(float)
            dy = g.f1.loc[ids].to_numpy(float) - b1f.f1.loc[ids].to_numpy(float)
            fam = np.array([i.split("_")[0] for i in ids])
            ok = ~np.isnan(x)
            x, dy, fam = x[ok], dy[ok], fam[ok]
            lo, hi = float(np.quantile(x, 0.02)), float(np.quantile(x, 0.98))

            curve = fit_curve(x, dy)
            point = crossing(GRID, curve, lo, hi) if curve is not None else None

            rng = np.random.default_rng(args.seed)
            fams = np.unique(fam)
            index = {f: np.where(fam == f)[0] for f in fams}
            boot = []
            for _ in range(args.n_boot):
                take = np.concatenate([index[f] for f in
                                       rng.choice(fams, len(fams), replace=True)])
                c = fit_curve(x[take], dy[take])
                if c is None:
                    continue
                boot.append(crossing(GRID, c, lo, hi))
            found = [b for b in boot if b is not None]
            share = len(found) / max(len(boot), 1)

            row = {
                "setting": setting, "method": method, "n": int(len(x)),
                "n_family": int(len(fams)),
                "identity_range_low": round(lo, 4),
                "identity_range_high": round(hi, 4),
                "crossing_identity": round(point, 4) if point is not None else "",
                "resamples_with_a_crossing": round(share, 4),
                "ci_low": round(float(np.quantile(found, 0.025)), 4) if len(found) > 50 else "",
                "ci_high": round(float(np.quantile(found, 0.975)), 4) if len(found) > 50 else "",
                "mean_delta_f1": round(float(dy.mean()), 6),
                "verdict": ("no crossing in range" if point is None else
                            "crossing estimated" if share >= 0.9 else
                            "crossing unstable across resamples"),
            }
            rows.append(row)
            if curve is not None:
                for xi, ci in zip(GRID, curve):
                    if lo <= xi <= hi:
                        curves.append({"setting": setting, "method": method,
                                       "identity": round(float(xi), 4),
                                       "delta_f1": round(float(ci), 6)})
            print(f"  {method:10s} n={len(x):6d} range [{lo:.2f}, {hi:.2f}]  "
                  f"crossing={row['crossing_identity'] or '-':>6}  "
                  f"found in {share:.0%} of resamples  -> {row['verdict']}")

    pd.DataFrame(rows).to_csv(OUT / "crossover.tsv", sep="\t", index=False)
    pd.DataFrame(curves).to_csv(
        ROOT / "results" / "plot_data" / "crossover_curves.tsv",
        sep="\t", index=False)
    print(f"\nwrote {(OUT / 'crossover.tsv').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
