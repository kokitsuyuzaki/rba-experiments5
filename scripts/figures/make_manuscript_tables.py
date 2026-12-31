#!/usr/bin/env python3
"""Render the manuscript's tables from the result files.

The tables are generated rather than typed so that every cell traces to a file
under ``results/``; nothing in the manuscript is transcribed by hand.

Writes manuscript/_table1.md ... _table3.md.
"""
from __future__ import annotations

import pathlib

import pandas as pd

REPO = pathlib.Path(__file__).resolve().parents[2]
OUT = REPO / "manuscript"

BENCHMARKS = [
    ("ArchiveII, as released by UFold",
     "results/predictions/archiveII_from_RNAStrAlign.tsv.gz", "RNAStrAlign",
     "/data/rba5/raw/ufold_gdrive/archiveII_ufold_ids.txt"),
    ("ArchiveII, full",
     "results/predictions/archiveII_from_RNAStrAlign.tsv.gz", "RNAStrAlign", None),
    ("TS0 (bpRNA-1m)", "results/predictions/TS0_from_TR0.tsv.gz", "TR0", None),
    ("TestSetA", "results/predictions/TestSetA_from_TrainSetA.tsv.gz", "TrainSetA", None),
    ("TestSetB", "results/predictions/TestSetB_from_TrainSetA.tsv.gz", "TrainSetA", None),
    ("bpRNA-new", "results/predictions/bpRNAnew_from_TR0.tsv.gz", "TR0", None),
]
SHOW = [("B1f_transfer_filtered", "1-NN transfer"),
        ("B3_retrieval_or_fold", "retrieval or fold"),
        ("B0_RNAfold", "RNAfold"),
        ("B5a_random_template", "random template")]


def md_table(header: list[str], rows: list[list[str]], align: str | None = None) -> str:
    sep = align or ("|" + "|".join(["---"] * len(header)) + "|")
    out = ["| " + " | ".join(header) + " |", sep]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out) + "\n"


def table1() -> str:
    rows = []
    for label, path, train, subset in BENCHMARKS:
        d = pd.read_csv(REPO / path, sep="\t")
        if subset:
            ids = {l.strip() for l in open(subset) if l.strip()}
            d = d[d.rna_id.isin(ids)]
        n = d.rna_id.nunique()
        vals = d.groupby("method").f_mx.mean()
        rows.append([label, train, f"{n:,}"] +
                    [f"{vals[m]:.3f}" if m in vals else "--" for m, _l in SHOW])
    header = ["test set", "training set", "n"] + [l for _m, l in SHOW]
    align = "|:--|:--|--:|" + "--:|" * len(SHOW)
    return ("Table 1. What a copy of one training RNA achieves, scored with each "
            "benchmark's own code. 1-NN transfer is the pre-declared primary "
            "baseline; random template is a negative control.\n\n"
            + md_table(header, rows, align)
            + "\n: {tbl-colwidths=\"[26,14,8,13,13,13,13]\"}\n")


def table2() -> str:
    d = pd.read_csv(REPO / "results/tables/benchmark_exposure.tsv", sep="\t")
    order = ["ArchiveII as released by UFold (393)", "ArchiveII, full (3966)",
             "TS0 from TR0", "TestSetA from TrainSetA", "TestSetB from TrainSetA",
             "bpRNA-new from TR0"]
    d = d.set_index("label").loc[[x for x in order if x in set(d.label)]].reset_index()
    rows = []
    for _, r in d.iterrows():
        rows.append([
            r.label, f"{int(r.n_test):,}",
            f"{int(r['L1_verbatim_in_training'])} "
            f"({int(r['L1_verbatim_in_training']) / int(r.n_test):.1%})",
            f"{int(r['L1s_same_sequence_and_structure'])} "
            f"({int(r['L1s_same_sequence_and_structure']) / int(r.n_test):.1%})",
            f"{r['L2_identity_median']:.3f}",
            f"{int(r['L2_at_least_0.95'])}",
            f"{r['L6_transfer_structure_f1_median']:.3f}",
        ])
    header = ["test set and training set", "n", "verbatim", "+ same structure",
              "median identity", "≥ 0.95", "median transfer F"]
    align = "|:--|--:|--:|--:|--:|--:|--:|"
    return ("Table 2. What each test set shares with the training set it is "
            "evaluated against. Sharing a sequence is a property of the benchmark, "
            "not a verdict on any method; only the third column, where the "
            "reference structure is present too, is direct label exposure.\n\n"
            + md_table(header, rows, align)
            + "\n: {tbl-colwidths=\"[30,8,13,14,12,8,15]\"}\n")


def table3() -> str:
    d = pd.read_csv(REPO / "results/tables/claim_audit_A01_MXfold2.tsv", sep="\t")
    d = d[d.baseline.isin(["B1f_transfer_filtered", "B3_retrieval_or_fold"])]
    name = {"A01-T2-seqwise": "T2 seq-wise, TS0",
            "A01-T2-famwise": "T2 family-wise, bpRNA-new",
            "A01-F3-TestSetA": "F3 TestSetA",
            "A01-F3-TestSetB": "F3 TestSetB"}
    short = {"B1f_transfer_filtered": "1-NN transfer", "B3_retrieval_or_fold": "retrieval or fold"}
    rows = []
    for _, r in d.iterrows():
        ci = (f"[{r.paired_ci_low:+.3f}, {r.paired_ci_high:+.3f}]"
              if pd.notna(r.paired_ci_low) else "--")
        diff = f"{r.paired_diff_proposed_minus_baseline:+.3f}" if pd.notna(
            r.paired_diff_proposed_minus_baseline) else "--"
        rows.append([name.get(r.comparison_id, r.comparison_id), short[r.baseline],
                     f"{r.proposed_published:.3f}",
                     f"{r.best_competitor_value:.3f}",
                     f"{r.baseline_value:.3f}", f"{r.original_margin:+.3f}",
                     f"{r.audited_margin:+.3f}", f"{diff} {ci}",
                     r.verdict.replace("_", " ")])
    header = ["comparison", "baseline", "proposed", "best comp.", "baseline",
              "orig. margin", "audited margin", "paired difference, 95% CI", "verdict"]
    align = "|:--|:--|--:|--:|--:|--:|--:|:--|:--|"
    return ("Table 3. MXfold2's own comparisons with the baselines inserted. The "
            "paired difference is proposed minus baseline over the sequences both "
            "scored, bootstrapped over Rfam family clusters. A lead that is lost "
            "does not make the original claim false where that claim named its "
            "competitors. The best competitor is named in @fig-audit.\n\n"
            + md_table(header, rows, align)
            + "\n: {tbl-colwidths=\"[17,11,8,8,8,8,9,19,12]\"}\n")


def main() -> None:
    for i, fn in enumerate((table1, table2, table3), start=1):
        path = OUT / f"_table{i}.md"
        path.write_text(fn())
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
