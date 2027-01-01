#!/usr/bin/env python
"""Score BPfold's released predictions with BPfold's own evaluation code.

Why this exists
---------------
Amendment A-23.  The Tier C audit scored BPfold's PDB test set with
``rba5.rnallm.f1_strict`` and got 0.759 where the paper reports 0.814.  A gap
that size between a published number and a rescoring of the published
predictions is either a different test set or a different scoring rule, and
until it is resolved nothing inserted into that table can be trusted.

It is the scoring rule.  ``BPfold/util/RNA_kit.py`` runs ``dispart_nc_pairs``
over *both* the prediction and the reference before counting, keeping only
pairs whose two bases form AU, UA, GC, CG, GU or UG.  Non-canonical reference
pairs are therefore not scored at all: they are neither true positives the
model must find nor false negatives it is punished for.  On PDB-derived
structures, which carry many non-canonical pairs, that is a large difference,
and it runs entirely in the published method's favour relative to a rule that
scores the full reference.

This script calls BPfold's own functions --- imported from the cloned repo,
not reimplemented --- on the same 116 files, so the comparison is between two
scoring rules and not between two implementations of one rule.

Outputs
-------
``results/tables/bpfold/official_metric_<set>.tsv``
    per RNA: official F1, our strict F1, the pair counts that differ
``results/tables/bpfold/official_metric_summary.tsv``
    per set and rule: mean and median, and the published value to compare

Usage::

    PYTHONPATH=/data/rba5/vendor/BPfold/src python \\
        scripts/audit/bpfold_official_metric.py
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, "/data/rba5/vendor/BPfold/src")

from rba5 import rnallm  # noqa: E402

try:
    from BPfold.util.RNA_kit import (  # noqa: E402
        cal_metric, connects2mat, dispart_nc_pairs, read_SS,
    )
except ImportError as exc:  # pragma: no cover - environment problem, not logic
    raise SystemExit(
        "BPfold's scorer is not importable.  Clone "
        "https://github.com/heqin-zhu/BPfold into /data/rba5/vendor/BPfold "
        f"({exc})"
    )

DATA = Path(os.environ.get("RBA5_DATA_ROOT", "/data/rba5")) / "raw" / "bpfold"
PRED_DIR = DATA / "extract_results" / "BPfold_test_results"
REF_DIR = DATA / "extract_data" / "BPfold_data"
OUT = ROOT / "results" / "tables" / "bpfold"

#: Published values, from the paper's Table 1 (Nature Communications 2025,
#: doi:10.1038/s41467-025-60048-1).  Quoted to compare against, never to
#: calibrate to.
PUBLISHED = {"PDB_test": 0.814}

SETS = {
    "PDB_test": {"pred": "PDB_test", "ref": "PDB_test"},
}


def ref_files(ref_root: Path) -> dict[str, Path]:
    """Every reference file under a set's directory, by stem.

    The PDB reference is split into TS1/TS2/TS3 subdirectories while the
    predictions are flat, so the lookup is by stem rather than by path.
    """
    out: dict[str, Path] = {}
    for p in ref_root.rglob("*"):
        if p.suffix.lower() in (".bpseq", ".ct", ".dbn", ".out") and p.is_file():
            out.setdefault(p.stem, p)
    return out


def pairs_from_connects(connects) -> set[tuple[int, int]]:
    """``connects`` (1-indexed partner array) as a set of 1-indexed pairs."""
    return {(i + 1, c) for i, c in enumerate(connects) if c and i + 1 < c}


def score_set(name: str, cfg: dict) -> pd.DataFrame:
    pred_root = PRED_DIR / cfg["pred"]
    refs = ref_files(REF_DIR / cfg["ref"])
    rows = []
    for pred_path in sorted(pred_root.glob("*.bpseq")):
        stem = pred_path.stem
        ref_path = refs.get(stem)
        if ref_path is None:
            rows.append({"rna_id": stem, "status": "no_reference"})
            continue

        gt_bases, gt_connects = read_SS(str(ref_path))
        pr_bases, pr_connects = read_SS(str(pred_path))
        seq = "".join(gt_bases).upper()
        if len(pr_bases) != len(gt_bases):
            rows.append({"rna_id": stem, "status": "length_mismatch"})
            continue

        # BPfold's rule: keep only canonical pairs, on both sides.
        gt_c, gt_nc = dispart_nc_pairs(seq, gt_connects)
        pr_c, pr_nc = dispart_nc_pairs(seq, pr_connects)
        official = cal_metric(connects2mat(pr_c), connects2mat(gt_c))

        # This project's rule: the full reference, no filtering.
        _p, _r, strict = rnallm.f1_strict(
            pairs_from_connects(pr_connects), pairs_from_connects(gt_connects))
        # And the same rule on the canonical-only reference, to show that the
        # filtering and not the formula is what moves the number.
        _p2, _r2, strict_canon = rnallm.f1_strict(
            pairs_from_connects(pr_c), pairs_from_connects(gt_c))

        rows.append({
            "rna_id": stem,
            "status": "ok",
            "length": len(seq),
            "n_ref_pairs": len(pairs_from_connects(gt_connects)),
            "n_ref_canonical": len(pairs_from_connects(gt_c)),
            "n_ref_noncanonical": len(pairs_from_connects(gt_nc)),
            "n_pred_pairs": len(pairs_from_connects(pr_connects)),
            "n_pred_canonical": len(pairs_from_connects(pr_c)),
            "f1_official": round(float(official["F1"]), 9),
            "f1_strict_full_reference": round(strict, 9),
            "f1_strict_canonical_reference": round(strict_canon, 9),
        })
    return pd.DataFrame(rows)


def score_baselines(name: str, cfg: dict) -> pd.DataFrame:
    """The project's own baselines under BPfold's rule, on the same RNAs.

    Once the published value is reproduced, the inserted baseline has to be
    scored the same way or the comparison is between two rules again.  The
    baselines' pair lists come from the existing run; only the scoring
    changes.
    """
    pred_path = ROOT / "results" / "predictions" / "bpfold" / f"{cfg['pred']}.tsv.gz"
    if not pred_path.exists():
        print(f"   (no baseline predictions at {pred_path.relative_to(ROOT)})")
        return pd.DataFrame()
    preds = pd.read_csv(pred_path, sep="\t")
    refs = ref_files(REF_DIR / cfg["ref"])

    rows = []
    for (rna_id, method), g in preds.groupby(["rna_id", "method"], sort=True):
        ref_path = refs.get(rna_id)
        if ref_path is None:
            continue
        gt_bases, gt_connects = read_SS(str(ref_path))
        seq = "".join(gt_bases).upper()
        gt_c, _gt_nc = dispart_nc_pairs(seq, gt_connects)
        gt_canon = pairs_from_connects(gt_c)

        row = g.iloc[0]
        # nn_baseline.encode writes "i-j,i-j,..." -- comma between pairs,
        # hyphen inside one.
        pred_pairs = set()
        if isinstance(row.get("pairs"), str) and row["pairs"]:
            for chunk in row["pairs"].split(","):
                if chunk:
                    i, j = chunk.split("-")
                    pred_pairs.add((int(i), int(j)))
        # Filter the prediction by the same canonical rule, against the same
        # sequence, so both sides are treated as BPfold treats them.
        pred_canon = {
            (i, j) for i, j in pred_pairs
            if 1 <= i <= len(seq) and 1 <= j <= len(seq)
            and (seq[i - 1] + seq[j - 1]) in {"AU", "UA", "GC", "CG", "GU", "UG"}
        }
        _p, _r, f1 = rnallm.f1_strict(pred_canon, gt_canon)
        rows.append({"rna_id": rna_id, "method": method,
                     # B_exact abstains where the sequence is not in training.
                     # An abstention is not a zero: it is reported as coverage
                     # and the score is conditional on answering, exactly as
                     # the rest of the audit reports it.
                     "abstained": int(row.get("abstained", 0) or 0),
                     "f1_official_rule": round(f1, 9),
                     "f1_as_published_audit": round(float(row["f1"]), 9)})
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="*", default=list(SETS))
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    summary = []
    for name in args.sets:
        df = score_set(name, SETS[name])
        path = OUT / f"official_metric_{name}.tsv"
        df.to_csv(path, sep="\t", index=False)
        ok = df[df.status == "ok"]
        print(f"{name}: {len(ok)} scored, {len(df) - len(ok)} skipped "
              f"-> {path.relative_to(ROOT)}")
        for rule in ("f1_official", "f1_strict_full_reference",
                     "f1_strict_canonical_reference"):
            summary.append({
                "set": name, "rule": rule, "n": len(ok),
                "mean_f1": round(float(ok[rule].mean()), 9),
                "median_f1": round(float(ok[rule].median()), 9),
                "published": PUBLISHED.get(name, ""),
                "mean_minus_published": (
                    round(float(ok[rule].mean()) - PUBLISHED[name], 9)
                    if name in PUBLISHED else ""),
            })
            print(f"   {rule:34s} mean {ok[rule].mean():.6f}  "
                  f"median {ok[rule].median():.6f}")
        if name in PUBLISHED:
            print(f"   {'published':34s} {PUBLISHED[name]:.6f}")
        nc = ok.n_ref_noncanonical
        print(f"   reference non-canonical pairs: {int(nc.sum())} over {len(ok)} RNAs, "
              f"{int((nc > 0).sum())} RNAs carry at least one "
              f"(median {statistics.median(nc)})")

        base = score_baselines(name, SETS[name])
        if not base.empty:
            bpath = OUT / f"official_metric_baselines_{name}.tsv"
            base.to_csv(bpath, sep="\t", index=False)
            for method, g in base.groupby("method"):
                ans = g[g.abstained == 0]
                summary.append({
                    "set": name, "rule": f"baseline:{method}",
                    "n": len(ans), "n_total": len(g),
                    "coverage": round(len(ans) / len(g), 9) if len(g) else "",
                    "mean_f1": round(float(ans.f1_official_rule.mean()), 9)
                               if len(ans) else "",
                    "median_f1": round(float(ans.f1_official_rule.median()), 9)
                                 if len(ans) else "",
                    "published": "", "mean_minus_published": "",
                })
                print(f"   {('baseline ' + method):34s} mean "
                      f"{ans.f1_official_rule.mean():.6f}  "
                      f"median {ans.f1_official_rule.median():.6f}  "
                      f"on {len(ans)}/{len(g)} answered  "
                      f"(audit rule gave {ans.f1_as_published_audit.mean():.6f})")

    s = pd.DataFrame(summary)
    s.to_csv(OUT / "official_metric_summary.tsv", sep="\t", index=False)
    print(f"wrote {(OUT / 'official_metric_summary.tsv').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
