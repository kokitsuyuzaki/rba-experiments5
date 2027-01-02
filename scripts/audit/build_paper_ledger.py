#!/usr/bin/env python
"""One ledger for every paper the audit has touched, across all rounds.

Why this exists
---------------
Round 5 §3.  Two counts had drifted apart from what the evidence supports.

The README and the report said "eight papers audited quantitatively".  Two of
those eight, ERNIE-RNA and RNAret, carry the verdict ``not_comparable`` in
``tier_d_audit.tsv``: no baseline was ever inserted into their tables, one
because the scoring rule could not be matched and one because there is no
anchor.  A paper we could not compare against is a paper we did not audit
quantitatively, and counting it inflates the only number a reader checks.

And ``master_audit.tsv`` was rebuilt in round 4 from the three papers of that
round, so MXfold2, UFold and TrioFold -- audited in earlier rounds, with
their tables still on disk -- vanished from the totals.

This reads every round's own output and produces one row per paper, with the
stages kept apart rather than collapsed into a single "audited" flag:

    screened          the literature search reached it
    claims_extracted  its claims are written down with quotes
    data_obtained     the data needed to re-run or re-score is on disk
    condition_rebuilt the published evaluation condition is reproduced
    b1f_inserted      the baseline actually sits in its table
    paired_stats      a paired interval exists for that comparison

``counts_as_quantitative`` is true only for ``b1f_inserted``.  Tier E and
``not_comparable`` never count, and a paper appears once however many tiers
it was reached at: ``tier`` is the strongest achieved, A > B > C > D > E.

Usage::

    python scripts/audit/build_paper_ledger.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

TAB = ROOT / "results" / "tables"
OUT = TAB / "paper_ledger.tsv"

TIER_ORDER = {"A": 5, "B": 4, "C": 3, "D": 2, "E": 1, "": 0}

#: Papers reached by the literature search and what became of them.  This is
#: the one hand-maintained part, and it holds only facts that are not in any
#: results file: the identifier of the paper and why a paper stopped where it
#: did.  Everything quantitative is read from the tables below.
#:
#: ``stop_reason`` is free text for a paper that did not reach insertion; it
#: is empty for one that did.
REGISTRY = [
    # --- audited quantitatively, earlier rounds -------------------------
    ("MXfold2", "Sato et al. 2021", "10.1038/s41467-021-21194-4", ""),
    ("UFold", "Fu et al. 2022", "10.1093/nar/gkab1074", ""),
    ("TrioFold", "2025", "10.1093/bib/bbaf311", ""),
    # --- audited quantitatively, round 4 --------------------------------
    ("sincFold2024", "Bugnon et al. 2024", "10.1093/bib/bbae271", ""),
    ("BPfold", "Zhu et al. 2025", "10.1038/s41467-025-60048-1", ""),
    ("Zablocki2025", "Zablocki et al. 2025", "10.1093/bib/bbaf137", ""),
    # --- audited quantitatively, round 5 --------------------------------
    # TU-Fold is the first Tier B entry in this project: the released
    # weights are run here rather than a published table read.
    ("TU-Fold", "2025", "github.com/.../tu_fold release v0.0.1", ""),
    # RiNALMo's nine ArchiveII family checkpoints are downloaded and its
    # splits rebuilt from the archive its own code fetches; the baseline is
    # inserted and scored under the paper's own metric.  Inference with the
    # checkpoints is queued behind the retraining grid on the single GPU, so
    # the model column of this row is not filled yet and the ledger says so
    # rather than borrowing a number from the paper.
    ("RiNALMo", "Penic et al. 2024", "arXiv:2403.00043", ""),
    # Szikszai et al.'s own splits are the ones this audit holds, and its
    # Table 3 reports both protocols per family, so the baseline goes into
    # both.  Tier D: the comparison is against published aggregates, and the
    # paper's thermodynamic column is RNAstructure 6.3 rather than RNAfold,
    # so the scoring rule is not certified by a shared program.
    ("Szikszai2022", "Szikszai et al. 2022",
     "10.1093/bioinformatics/btac415", ""),
    # structRFM's ssp split is TS0 and TR0 by identifier, not just by count,
    # so its condition is already rebuilt and the baseline carries over.  Its
    # own predictions are outstanding: the checkpoint is on disk and the GPU
    # is committed to the retraining grid, so this row is condition_rebuilt
    # without a paired comparison, and is not counted as one.
    ("structRFM", "2025", "10.5281/zenodo.16754363", ""),
    # --- reached, not comparable ----------------------------------------
    ("ERNIE-RNA", "Yin et al. 2025", "10.1038/s41467-025-60572-0",
     "scoring rule does not match: their RNAfold on TS0 is 0.492 against our "
     "0.508 on the same 1,305 RNAs, and bpRNA-new differs in size "
     "(5,388 against 5,401)"),
    ("RNAret", "2025", "10.5281/zenodo.18313475",
     "no anchor: the published table carries no thermodynamic method whose "
     "value we can reproduce, so the evaluation condition is not certified"),
    ("NTFold", "2026", "PMC12845834",
     "anchor rejected: their RNAfold on ArchiveII is 0.631 against our 0.581"),
    ("CNNfold", "2022", "PMC8812003",
     "anchor rejected: their RNAfold on ArchiveII is 0.592 against our 0.581, "
     "and its RNAstralign baseline row is transcribed from the E2Efold series"),
    ("SPOT-RNA", "Singh et al. 2019", "10.1038/s41467-019-13395-9",
     "test sets TS1/TS2/TS3 are not held in a form that lets us rebuild the "
     "training set"),
    ("SPOT-RNA-2D", "Singh et al. 2022", "PMC9364379",
     "different task: contact maps, not secondary structure"),
]


def tier_from_tables() -> dict[str, str]:
    """Strongest tier reached per paper, from the tables that record one."""
    tier: dict[str, str] = {}

    def note(paper: str, t: str) -> None:
        if TIER_ORDER.get(t, 0) > TIER_ORDER.get(tier.get(paper, ""), 0):
            tier[paper] = t

    reg = TAB / "benchmark_registry.tsv"
    if reg.exists():
        for r in csv.DictReader(reg.open(), delimiter="\t"):
            note(r["paper"], r["tier"])
    td = TAB / "tier_d_audit.tsv"
    if td.exists():
        for r in csv.DictReader(td.open(), delimiter="\t"):
            note(r["paper"], "D")
    # The two earliest audits are Tier C: released per-sequence predictions
    # rescored.  Their own tables say so in the file name, not in a column.
    for paper, path in (("MXfold2", "claim_audit_A01_MXfold2.tsv"),
                        ("UFold", "claim_audit_A02_UFold.tsv")):
        if (TAB / path).exists():
            note(paper, "C")
    # Round 5's two run-the-model audits.  TU-Fold is Tier B outright: its
    # own weights produced the predictions being scored.  RiNALMo is held at
    # C until its checkpoints have run -- what exists for it now is the
    # baseline on its own splits under its own metric, not a re-inference.
    if (TAB / "tufold" / "summary.tsv").exists():
        note("TU-Fold", "B")
    if (TAB / "rinalmo" / "baselines_famfold.tsv").exists():
        note("RiNALMo", "C")
    if (TAB / "szikszai" / "szikszai_table3_audit.tsv").exists():
        note("Szikszai2022", "D")
    if (TAB / "structrfm" / "split_check.tsv").exists():
        note("structRFM", "C")
    return tier


def inserted_from_tables() -> dict[str, dict]:
    """Which papers actually have the baseline in one of their tables."""
    out: dict[str, dict] = {}

    def bump(paper: str, n_comparisons: int, paired: bool, source: str) -> None:
        d = out.setdefault(paper, {"n_comparisons": 0, "paired_stats": False,
                                   "sources": set()})
        d["n_comparisons"] += n_comparisons
        d["paired_stats"] = d["paired_stats"] or paired
        d["sources"].add(source)

    for paper, path in (("MXfold2", "claim_audit_A01_MXfold2.tsv"),
                        ("UFold", "claim_audit_A02_UFold.tsv")):
        p = TAB / path
        if p.exists():
            df = pd.read_csv(p, sep="\t")
            bump(paper, len(df), "ci_low" in df.columns or "audited_margin" in df.columns,
                 path)

    ma = TAB / "master_audit.tsv"
    if ma.exists():
        df = pd.read_csv(ma, sep="\t")
        b1f = df[df.method == "B1f"]
        for paper, g in b1f.groupby("paper"):
            bump(paper, len(g), "ci_low" in g.columns, "master_audit.tsv")

    tu = TAB / "tufold" / "summary.tsv"
    if tu.exists():
        df = pd.read_csv(tu, sep="\t")
        contrasts = df[df.method.str.startswith("B1f_minus")]
        if len(contrasts):
            bump("TU-Fold", len(contrasts), True, "tufold/summary.tsv")

    ri = TAB / "rinalmo" / "baselines_famfold.tsv"
    if ri.exists():
        df = pd.read_csv(ri, sep="\t")
        # One comparison per held-out family once the checkpoints have run;
        # until then the baseline stands alone and nothing is paired.
        bump("RiNALMo", int(df[df.method == "B1f"].shape[0]), False,
             "rinalmo/baselines_famfold.tsv")

    sr = TAB / "structrfm" / "split_check.tsv"
    if sr.exists():
        rows = list(pd.read_csv(sr, sep="\t").itertuples())
        if any(getattr(r, "identical", False) is True for r in rows):
            # The condition is rebuilt and the baseline applies, but no model
            # prediction has been scored against it yet, so there is no
            # comparison to count.
            bump("structRFM", 0, False, "structrfm/split_check.tsv")

    sz = TAB / "szikszai" / "szikszai_table3_audit.tsv"
    if sz.exists():
        df = pd.read_csv(sz, sep="\t")
        # Two protocols per family, and the per-family contrast is clustered
        # on the family, which is the paper's own unit of report.
        bump("Szikszai2022", 2 * len(df), True,
             "szikszai/szikszai_table3_audit.tsv")

    td = TAB / "tier_d_audit.tsv"
    if td.exists():
        df = pd.read_csv(td, sep="\t")
        for paper, g in df.groupby("paper"):
            ok = g[~g.verdict.str.startswith("not_comparable")]
            if len(ok):
                # Tier D has no per-sequence pairing by construction.
                bump(paper, len(ok), False, "tier_d_audit.tsv")
    return out


def main() -> int:
    tiers = tier_from_tables()
    inserted = inserted_from_tables()

    rows = []
    for paper, cite, doi, stop in REGISTRY:
        ins = inserted.get(paper)
        not_comparable = bool(stop)
        rows.append({
            "paper": paper,
            "citation": cite,
            "doi_or_id": doi,
            "screened": True,
            "claims_extracted": True,
            "data_obtained": bool(ins) or paper in {"ERNIE-RNA", "RNAret"},
            "condition_rebuilt": bool(ins),
            # Having the condition rebuilt is not the same as having the
            # baseline in the paper's table.  structRFM's split is verified
            # identical to TS0, so its condition is rebuilt, but nothing of
            # its own has been scored against the baseline yet and it must
            # not raise the headline count.  A row counts only once there is
            # at least one comparison behind it.
            "b1f_inserted": (bool(ins) and ins["n_comparisons"] > 0
                             and not not_comparable),
            "n_comparisons": ins["n_comparisons"] if ins else 0,
            "paired_stats": bool(ins and ins["paired_stats"]) and not not_comparable,
            "tier": tiers.get(paper, "E"),
            "not_comparable": not_comparable,
            "stop_reason": stop,
            "evidence": ";".join(sorted(ins["sources"])) if ins else "",
        })

    df = pd.DataFrame(rows)
    df["counts_as_quantitative"] = df.b1f_inserted & ~df.not_comparable
    df = df.sort_values(["counts_as_quantitative", "tier", "paper"],
                        ascending=[False, True, True])
    df.to_csv(OUT, sep="\t", index=False)

    n_q = int(df.counts_as_quantitative.sum())
    print(df[["paper", "tier", "b1f_inserted", "paired_stats", "n_comparisons",
              "not_comparable", "counts_as_quantitative"]].to_string(index=False))
    print()
    print(f"screened:                 {len(df)}")
    print(f"claims extracted:         {int(df.claims_extracted.sum())}")
    print(f"data obtained:            {int(df.data_obtained.sum())}")
    print(f"condition rebuilt:        {int(df.condition_rebuilt.sum())}")
    print(f"baseline inserted:        {n_q}")
    print(f"paired statistics:        {int(df.paired_stats.sum())}")
    print(f"not comparable:           {int(df.not_comparable.sum())}")
    print(f"by tier: " + ", ".join(
        f"{t}={int((df[df.counts_as_quantitative].tier == t).sum())}"
        for t in "ABCDE"))
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
