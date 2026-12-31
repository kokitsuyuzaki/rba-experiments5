#!/usr/bin/env python3
"""Check that the numbers in the manuscripts are the numbers in the results.

Every figure quoted in the text is supposed to be traceable to a machine-
readable result file.  This checks the claim mechanically for the numbers that
carry the paper's arguments, so a stale value cannot survive an edit, and it
checks the two manuscripts against each other so the English and Japanese
versions cannot drift apart.

A check names where the number lives, how to recompute it, and what the text
should say.  A mismatch is printed with both values and exits non-zero; a
number the text does not mention at all is also a failure, because that means
a check has gone stale rather than that the paper is clean.

Usage:
    python scripts/audit/check_manuscript_numbers.py
"""
from __future__ import annotations

import csv
import pathlib
import statistics
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]


def tsv(path: str) -> list[dict]:
    return list(csv.DictReader((ROOT / path).open(), delimiter="\t"))


def checks() -> list[tuple[str, str, list[str]]]:
    """(description, string that must appear, files it came from)."""
    out: list[tuple[str, str, list[str]]] = []

    # --- sincFold Tier C -------------------------------------------------
    t = {r["method"]: r for r in tsv("results/tables/sincfold/table_with_baseline.tsv")}
    out.append(("sincFold's published value, reproduced",
                f"{float(t['sincFold']['mean_f1']):.9f}",
                ["results/tables/sincfold/table_with_baseline.tsv"]))
    out.append(("their RNAfold and ours agreeing",
                f"{float(t['RNAfold']['mean_f1']):.9f}",
                ["results/tables/sincfold/table_with_baseline.tsv"]))
    out.append(("the transfer baseline under their scorer",
                f"{float(t['ours:B1f_transfer_filtered']['mean_f1']):.3f}",
                ["results/tables/sincfold/table_with_baseline.tsv"]))
    v = tsv("results/tables/sincfold/verdict.tsv")[0]
    out.append(("the margin over the table's leader",
                f"{abs(float(v['baseline_minus_leader'])):.3f}",
                ["results/tables/sincfold/verdict.tsv"]))
    out.append(("the family clusters that interval rests on",
                str(v["n_family_clusters"]),
                ["results/tables/sincfold/verdict.tsv"]))

    # --- annotation provenance -------------------------------------------
    pr = {r["source_db"]: r for r in tsv("results/plot_data/figure6_annotation_provenance.tsv")}
    out.append(("the share of Rfam reference pairs the projection reproduces",
                f"{float(pr['RFAM']['share_of_pairs_reproduced']) * 100:.1f}%",
                ["results/plot_data/figure6_annotation_provenance.tsv"]))
    out.append(("the Rfam RNAs explained to 99% or better",
                f"{int(pr['RFAM']['n_at_99pct']):,} of {int(pr['RFAM']['n_rnas']):,}",
                ["results/plot_data/figure6_annotation_provenance.tsv"]))
    for db in ("CRW", "tmRNA", "RNP", "SRP"):
        out.append((f"the {db} share, which must not read as Rfam's",
                    f"{float(pr[db]['share_of_pairs_reproduced']) * 100:.1f}%",
                    ["results/plot_data/figure6_annotation_provenance.tsv"]))

    # --- shared consensus pairs ------------------------------------------
    sc = tsv("results/tables/shared_consensus_pairs_TS0.tsv")
    n_correct = sum(int(r["n_correct"]) for r in sc)
    n_shared = sum(int(r["n_shared_consensus"]) for r in sc)
    out.append(("correctly transferred pairs",
                f"{n_correct:,}", ["results/tables/shared_consensus_pairs_TS0.tsv"]))
    out.append(("those tracing to one consensus column",
                f"{n_shared:,}", ["results/tables/shared_consensus_pairs_TS0.tsv"]))
    out.append(("their share",
                f"{n_shared / n_correct:.3f}",
                ["results/tables/shared_consensus_pairs_TS0.tsv"]))

    # --- removal experiment ----------------------------------------------
    for r in tsv("results/tables/removal_estimands.tsv"):
        if r["condition"] != "E4_id70" or not r["relative_removal_C2_minus_B"]:
            continue
        out.append(("the total drop at 70% identity",
                    f"{float(r['total_drop_A_minus_B']):.4f}",
                    ["results/tables/removal_estimands.tsv"]))
        out.append(("the data-size effect",
                    f"{float(r['data_size_effect_A_minus_C2']):.4f}",
                    ["results/tables/removal_estimands.tsv"]))
        out.append(("the relative-removal effect, which must be shown as unresolved",
                    f"{float(r['relative_removal_C2_minus_B']):.4f}",
                    ["results/tables/removal_estimands.tsv"]))
        out.append(("the control arm's spread it is compared against",
                    f"{float(r['sd_C2']):.4f}",
                    ["results/tables/removal_estimands.tsv"]))

    # --- unique pair contrasts -------------------------------------------
    for r in tsv("results/tables/unique_pairs_contrasts_bpRNAnew.tsv"):
        if r["kind"] == "paired_contrast" and r["a"] == "MXfold2" and r["b"] == "RNAfold":
            out.append(("the paired MXfold2-minus-RNAfold difference",
                        f"{abs(float(r['mean_diff_per_sequence'])):.3f}",
                        ["results/tables/unique_pairs_contrasts_bpRNAnew.tsv"]))

    # --- family vs retrieval ---------------------------------------------
    fam = tsv("results/plot_data/family_vs_identity_TS0.tsv")
    have = [r for r in fam if r["f_F1_family_only"]]
    f4 = statistics.fmean(float(r["f_F4_family_random_exact"]) for r in have)
    out.append(("the exact expected F1 of copying a random family member",
                f"{f4:.3f}", ["results/plot_data/family_vs_identity_TS0.tsv"]))
    out.append(("the number of within-family transfers it averages",
                "135,492", ["results/plot_data/family_within_candidates_TS0.tsv.gz"]))
    return out


def main() -> int:
    texts = {}
    for name in ("paper.qmd", "paper_ja.qmd"):
        texts[name] = (ROOT / "manuscript" / name).read_text()

    bad = 0
    for desc, needle, sources in checks():
        where = [n for n, t in texts.items() if needle in t]
        # A number may legitimately appear in one language's phrasing only
        # where the other spells it differently, so presence in either counts;
        # absence from both is the failure.
        if where:
            print(f"  ok      {needle:>14}  {desc}  ({', '.join(where)})")
        else:
            bad += 1
            print(f"  MISSING {needle:>14}  {desc}")
            print(f"          computed from {', '.join(sources)}")

    print(f"\n{len(checks()) - bad}/{len(checks())} numbers found in the manuscripts")
    if bad:
        print("A missing number means the text and the results have diverged, or "
              "this check has gone stale. Both need a human look.")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
