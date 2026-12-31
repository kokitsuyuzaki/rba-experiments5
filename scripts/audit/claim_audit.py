#!/usr/bin/env python3
"""Insert the missing baselines into a paper's own comparison table (Phase 6).

Reads the published values transcribed from the paper (with their printed
precision), the per-sequence predictions of the reconstructed rows, and emits:

  results/tables/claim_audit.tsv       one row per comparison
  results/tables/audited_tables.tsv    the paper's table with the baselines added

Rules, from ``docs/analysis_plan.md`` §8:

* the proposed method's value is the published one, with the reconstructed
  value reported beside it;
* the best eligible competitor is the highest published competitor value;
* a change of lead inside half of the published table's last digit is a
  ``tie_within_rounding``, not a flip;
* a numerical flip and a statistically supported flip are labelled apart; the
  bootstrap resamples clusters, and runs only where both arms have
  per-sequence values.

Usage:
    python scripts/audit/claim_audit.py --audit A01_MXfold2 \
        --predictions results/predictions/TS0_from_TR0.tsv.gz \
                      results/predictions/bpRNAnew_from_TR0.tsv.gz \
        --rerun MXfold2=TS0:/data/rba5/rerun/mxfold2_TR0/TS0.result \
        --clusters TS0=results/tables/clusters_TS0.tsv
"""
from __future__ import annotations

import argparse
import csv
import gzip
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from rba5.stats import (audit_comparison, margins, paired_difference,
                        tie_within_rounding)  # noqa: E402

BASELINES = ["B1f_transfer_filtered", "B1_transfer", "B3_retrieval_or_fold",
             "B2_knn3", "B0_RNAfold", "B5a_random_template", "B5b_length_matched",
             "B5c_shuffled_label"]
PRIMARY_BASELINE = "B1f_transfer_filtered"


def read_predictions(paths: list[str]) -> dict[tuple[str, str], dict[str, float]]:
    """(test_set, method) -> {rna_id: F under the paper's own scoring}."""
    out: dict[tuple[str, str], dict[str, float]] = {}
    for p in paths:
        opener = gzip.open if str(p).endswith(".gz") else open
        with opener(p, "rt") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                key = (row["test_set"], row["method"])
                out.setdefault(key, {})[row["rna_id"]] = float(row["f_mx"])
    return out


def read_rerun(spec: str) -> tuple[str, str, dict[str, float]]:
    """``Method=TestSet:/path/to/file.result`` from mxfold2's own output."""
    method, rest = spec.split("=", 1)
    test_set, path = rest.split(":", 1)
    cols = ["file", "length", "time", "score", "TP", "TN", "FP", "FN", "SEN", "PPV", "F", "MCC"]
    vals: dict[str, float] = {}
    with open(path) as fh:
        for row in csv.DictReader(fh, fieldnames=cols):
            # Path.stem strips whatever follows the last dot, and ArchiveII
            # names carry dots of their own ("srp_Caul.cres._AE005673" would
            # become "srp_Caul.cres"), so only a known extension comes off.
            name = pathlib.PurePosixPath(row["file"].strip()).name
            for ext in (".bpseq", ".ct", ".dbn", ".fa"):
                if name.endswith(ext):
                    name = name[: -len(ext)]
                    break
            rna_id = name
            vals[rna_id] = float(row["F"])
    return method, test_set, vals


def read_clusters(specs: list[str]) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for spec in specs:
        name, path = spec.split("=", 1)
        mapping: dict[str, str] = {}
        with open(path) as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                mapping[row["rna_id"]] = row["cluster_id"]
        out[name] = mapping
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", required=True)
    ap.add_argument("--predictions", nargs="+", required=True)
    ap.add_argument("--rerun", nargs="*", default=[])
    ap.add_argument("--clusters", nargs="*", default=[])
    ap.add_argument("--repo", default=str(pathlib.Path(__file__).resolve().parents[2]))
    args = ap.parse_args()

    repo = pathlib.Path(args.repo)
    published_path = repo / "docs" / "audits" / args.audit / "published_values.tsv"
    published = list(csv.DictReader(published_path.open(), delimiter="\t"))

    preds = read_predictions(args.predictions)
    reruns: dict[tuple[str, str], dict[str, float]] = {}
    for spec in args.rerun:
        m, t, v = read_rerun(spec)
        reruns[(t, m)] = v
    clusters = read_clusters(args.clusters)

    by_comparison: dict[str, list[dict]] = {}
    for row in published:
        by_comparison.setdefault(row["comparison_id"], []).append(row)

    audit_rows, table_rows = [], []
    for comp_id, rows in by_comparison.items():
        test_set = rows[0]["test_set"]
        train_set = rows[0]["train_set"]
        claim_id = rows[0]["claim_id"]
        decimals = int(rows[0]["decimals"])
        proposed_row = next(r for r in rows if r["role"] == "proposed")
        proposed = float(proposed_row["value"])
        competitors = {r["method"]: float(r["value"]) for r in rows if r["role"] == "competitor"}
        best_name = max(competitors, key=lambda k: competitors[k])
        best_value = competitors[best_name]

        # the paper's own rows, with our reconstruction beside them
        for r in rows:
            rerun_vals = reruns.get((test_set, r["method"]))
            if rerun_vals is None and r["method"] == "RNAfold":
                rerun_vals = preds.get((test_set, "B0_RNAfold"))
            recon = (sum(rerun_vals.values()) / len(rerun_vals)) if rerun_vals else float("nan")
            table_rows.append({
                "audit_id": args.audit, "comparison_id": comp_id, "test_set": test_set,
                "train_set": train_set, "method": r["method"], "kind": r["role"],
                "metric": r["metric"], "published": r["value"],
                "reconstructed": f"{recon:.4f}" if recon == recon else "",
                "reproduction_delta": f"{recon - float(r['value']):+.4f}" if recon == recon else "",
                "source": r["source"],
            })

        # the inserted baselines
        for b in BASELINES:
            vals = preds.get((test_set, b))
            if not vals:
                continue
            mean = sum(vals.values()) / len(vals)
            table_rows.append({
                "audit_id": args.audit, "comparison_id": comp_id, "test_set": test_set,
                "train_set": train_set, "method": b, "kind": "added_baseline",
                "metric": rows[0]["metric"], "published": "", "reconstructed": f"{mean:.4f}",
                "reproduction_delta": "", "source": "this work",
            })

            m = margins(proposed, best_value, mean)
            # paired bootstrap, only where both arms have per-sequence values
            supported = None
            paired = {}
            prop_vals = reruns.get((test_set, proposed_row["method"]))
            if prop_vals:
                cl = clusters.get(test_set, {})
                paired = paired_difference(prop_vals, vals, cl)
                supported = paired["excludes_zero"]
            audit_rows.append({
                "audit_id": args.audit, "claim_id": claim_id, "comparison_id": comp_id,
                "test_set": test_set, "train_set": train_set, "metric": rows[0]["metric"],
                "baseline": b, "is_primary_baseline": b == PRIMARY_BASELINE,
                "proposed_method": proposed_row["method"], "proposed_published": proposed,
                # best_competitor / best_competitor_value and the two
                # published_leader fields all come from audit_comparison below,
                # so they are not set a second time here.
                "baseline_value": round(mean, 6),
                **{k: round(v, 4) for k, v in m.items()},
                # Whether the proposed method led its own table is recorded
                # separately from whether the baseline passed it: a method that
                # sat third was not claiming the lead, and a baseline passing it
                # overturns nothing the paper asserted.
                **{k: v for k, v in audit_comparison(
                    proposed, competitors, mean,
                    decimals=decimals, supported=supported,
                    proposed_name=proposed_row["method"],
                ).items() if k not in ("original_margin", "audited_margin", "margin_reduction")},
                "baseline_beats_best_competitor": mean > best_value
                    and not tie_within_rounding(mean, best_value, decimals),
                "paired_n": paired.get("n", ""), "paired_n_cluster": paired.get("n_cluster", ""),
                "paired_diff_proposed_minus_baseline": round(paired["diff"], 4) if paired else "",
                "paired_ci_low": round(paired["ci_low"], 4) if paired else "",
                "paired_ci_high": round(paired["ci_high"], 4) if paired else "",
                "paired_wins": paired.get("wins", ""), "paired_losses": paired.get("losses", ""),
            })

    out_dir = repo / "results" / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows_out in (("claim_audit", audit_rows), ("audited_tables", table_rows)):
        path = out_dir / f"{name}_{args.audit}.tsv"
        with path.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows_out[0]), delimiter="\t")
            w.writeheader()
            w.writerows(rows_out)
        print(f"wrote {path} ({len(rows_out)} rows)")


if __name__ == "__main__":
    main()
