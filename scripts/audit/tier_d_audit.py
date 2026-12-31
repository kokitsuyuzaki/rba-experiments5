#!/usr/bin/env python3
"""Audit published comparison tables we cannot rerun, using RNAfold as the anchor.

Tier A to C audits rescore per sequence and support paired tests.  Tier D has
only the published means, and the plan excludes it from paired testing -- but
not from quantitative comparison, which is what this does.

The difficulty with inserting our baseline into someone else's table is that
"F1 on TS0" is not one number: papers differ in whether undefined scores count
as zero, whether pairs are pooled or averaged per sequence, and whether a shift
tolerance is allowed.  Comparing across rules would manufacture differences
that are differences of arithmetic.

So each table is anchored.  RNAfold appears in nearly all of them, is
deterministic, and nobody retrains it, so its published value is a fingerprint
of the scoring rule.  Where a paper's RNAfold on a test set matches ours to the
precision printed, we take the rule to agree and insert our baseline into that
table.  Where it does not, we insert nothing and report only what the table
says about itself -- which is still worth reporting, because a proposed
method's margin over the classical methods *inside its own table* needs no
agreement with us at all.

Usage:
    python scripts/audit/tier_d_audit.py \
        --published docs/audits/tier_d/published_tables.tsv \
        --ours results/tables/tier_d_our_baselines.tsv \
        --out results/tables/tier_d_audit.tsv
"""
from __future__ import annotations

import argparse
import collections
import csv
import pathlib


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--published", required=True)
    ap.add_argument("--ours", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    pub = list(csv.DictReader(open(args.published), delimiter="\t"))
    ours = {
        (r["test_set"], r["method"]): float(r["value"])
        for r in csv.DictReader(open(args.ours), delimiter="\t")
    }
    # Our baselines carry their condition codes; published tables name the tool.
    ALIAS = {"RNAfold": "B0_RNAfold", "CONTRAfold": "CONTRAfold"}

    def ours_get(test_set, method):
        return ours.get((test_set, ALIAS.get(method, method)), "")

    by_table = collections.defaultdict(list)
    for r in pub:
        by_table[(r["audit_id"], r["paper"], r["table"], r["test_set"])].append(r)

    out_rows = []
    for (aid, paper, table, test_set), rows in sorted(by_table.items()):
        # A table audited at a stronger tier is not also a Tier D result: the
        # sincFold table is now rescored from its published per-sequence
        # predictions, so counting it here too would inflate the paper count.
        if any(r.get("notes", "").startswith("SUPERSEDED") for r in rows):
            print(f"{paper} {table}: superseded by a stronger tier, "
                  f"not counted at Tier D")
            continue
        proposed = [r for r in rows if r["role"] == "proposed"]
        comps = {r["method"]: float(r["value"]) for r in rows if r["role"] == "competitor"}
        if not proposed or not comps:
            continue
        p = proposed[0]
        pv = float(p["value"])
        leader = max(comps, key=lambda k: comps[k])
        anchor_ok = p["anchor_matches_ours"].strip().lower() == "yes"

        row = {
            "audit_id": aid, "paper": paper, "table": table, "test_set": test_set,
            "tier": "D", "proposed_method": p["method"], "proposed_value": pv,
            "published_leader": leader, "published_leader_value": comps[leader],
            "proposed_was_top": pv >= comps[leader],
            "margin_over_published_leader": round(pv - comps[leader], 4),
            "metric_as_printed": p["metric"],
            "anchor_method": p["anchor_method"],
            # A table may carry no thermodynamic anchor at all, which is a
            # different state from an anchor that disagrees: there is nothing
            # to calibrate the scoring rule against, so no baseline goes in.
            "anchor_published": (float(p["anchor_value"])
                                 if p["anchor_value"].strip() else ""),
            "anchor_ours": ours_get(test_set, p["anchor_method"]),
            "scoring_rule_agrees_with_ours": anchor_ok,
        }
        # The classical comparators present in the table, so the reader can see
        # how much of the lead is over a thermodynamic or CRF method.
        classical = {k: v for k, v in comps.items()
                     if k in ("RNAfold", "CONTRAfold", "Eternafold", "LinearFold",
                              "LinearPartition-C", "Mfold", "RNAstructure")}
        if classical:
            best_cl = max(classical, key=lambda k: classical[k])
            row["best_classical"] = best_cl
            row["best_classical_value"] = classical[best_cl]
            row["margin_over_best_classical"] = round(pv - classical[best_cl], 4)

        if anchor_ok:
            b = ours.get((test_set, "B1f_transfer_filtered"))
            b3 = ours.get((test_set, "B3_retrieval_or_fold"))
            row["our_transfer_baseline"] = b if b is not None else ""
            row["our_retrieval_or_fold"] = b3 if b3 is not None else ""
            if b is not None:
                row["baseline_beats_proposed"] = b > pv
                row["baseline_beats_published_leader"] = b > max(pv, comps[leader])
                row["audited_margin"] = round(pv - max(comps[leader], b), 4)
                row["verdict"] = (
                    "baseline_leads_table_tier_D" if b > max(pv, comps[leader])
                    else "baseline_passes_proposed_tier_D" if b > pv
                    else "lead_retained_tier_D"
                )
        else:
            row["our_transfer_baseline"] = ""
            # No anchor and a disagreeing anchor are different findings.  The
            # first means the rule was never testable; the second means it was
            # tested and failed.  Both block insertion, for different reasons.
            row["verdict"] = ("not_comparable_no_anchor"
                              if not str(p["anchor_value"]).strip()
                              else "not_comparable_scoring_rule_differs")
        out_rows.append(row)

    fields = sorted({k for r in out_rows for k in r},
                    key=lambda k: (k not in ("audit_id", "paper", "table", "test_set"), k))
    outp = pathlib.Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    with outp.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for r in out_rows:
            w.writerow({k: r.get(k, "") for k in fields})

    print(f"{len(out_rows)} published tables audited at Tier D\n")
    for r in out_rows:
        print(f"{r['paper']:<11}{r['table']:<9}{r['test_set']:<11}"
              f"{r['proposed_method'][:22]:<23}{r['proposed_value']:.3f}  "
              f"top={str(r['proposed_was_top']):<6}"
              f"over leader {r['margin_over_published_leader']:+.3f}  "
              + (f"over best classical {r['margin_over_best_classical']:+.3f}"
                 if "margin_over_best_classical" in r
                 else "no classical comparator in the table"))
        print(f"{'':<11}{r['verdict']}"
              + (f"   our baseline {r['our_transfer_baseline']}" if r["our_transfer_baseline"] != "" else "")
              + f"   [anchor {r['anchor_method']} {r['anchor_published']} vs ours {r['anchor_ours']}]")
    print(f"\nwrote {outp}")


if __name__ == "__main__":
    main()
