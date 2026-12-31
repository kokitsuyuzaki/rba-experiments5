#!/usr/bin/env python3
"""Second-pass screen: undo the title-only exclusion of RNA language models.

The first screen (screen_candidates.py) decided on titles alone.  For RNA
language and foundation models that is the wrong instrument, because most of
them announce the model in the title and report secondary-structure prediction
as one downstream task in the results.  The first pass therefore threw out
RiNALMo as `off_topic` and ERNIE-RNA as `lm_without_structure_in_title` --
the latter despite the words "structure-enhanced" being in its own title.

This pass does not decide inclusion.  It moves anything that looks like an RNA
language or foundation model out of `exclude` and into `needs_fulltext`, which
is a question, not an answer: the abstract, methods, supplementary tables and
the repository's evaluation scripts settle it.  Nothing is included here on
the strength of a title either.

It also merges records that are the same paper arriving twice, once under a
DOI and once under a PMCID (UFold-X, among others), so the funnel counts
papers rather than identifiers.
"""
from __future__ import annotations

import argparse
import csv
import pathlib
import re
import sys

# Signals that a record is an RNA language / foundation model paper.  Broad on
# purpose: the cost of a false positive here is one full text read, while the
# cost of a false negative is a paper silently missing from the audit.
LM_SIGNALS = [
    r"\blanguage model\b", r"\bfoundation model\b", r"\bpre-?train", r"\bLLM\b",
    r"\bBERT\b", r"\bERNIE\b", r"\bGPT\b", r"\btransformer\b", r"\bembedding",
    r"\bself-supervised\b", r"\brepresentation learning\b", r"\bgeneral-purpose\b",
    r"RNA-FM", r"RiNALMo", r"RNAErnie", r"ERNIE-RNA", r"Uni-RNA", r"RNA-MSM",
    r"HydraRNA", r"ProtRNA", r"BiRNA", r"NucleicBERT", r"RNAret", r"\bRNAformer\b",
]
LM_RE = re.compile("|".join(LM_SIGNALS), re.I)

# Records whose titles put them out of scope whatever the architecture.  These
# are tasks this project does not audit, not merely different model families.
STILL_OUT = re.compile(
    r"\b(tertiary|3D structure|crystal|cryo-?EM|docking|drug design|"
    r"protein structure prediction|gene expression prediction|"
    r"single-?cell|variant effect|splic\w+ prediction|"
    r"subcellular localization|coding potential|"
    # Other downstream tasks.  A foundation model evaluated only on these does
    # not enter a secondary-structure audit, and its title says which task it
    # is -- unlike the structure question, which titles leave open.
    r"siRNA|miRNA|microRNA|tsRNA|lncRNA|long non-?coding|circRNA|piRNA|"
    r"disease association|binding site|target-?site|interaction prediction|"
    r"synonymous mutation|RNA design|programmable RNA|RNA device|"
    r"efficacy|annotation|regulatory inference|post-?transcriptional|"
    r"precursor recognition|functional inference|CLIP-?seq)\b",
    re.I,
)


def norm_title(t: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--screening", default="docs/literature/screening.tsv")
    ap.add_argument("--out", default="docs/literature/screening.tsv")
    ap.add_argument("--report", default="docs/literature/rescreen_report.tsv")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.screening), delimiter="\t"))
    if not rows:
        sys.exit("empty screening file")

    # --- merge duplicate records of the same paper -------------------------
    by_title: dict[str, list[dict]] = {}
    for r in rows:
        by_title.setdefault(norm_title(r["title"]), []).append(r)
    merged, dupes = [], 0
    for group in by_title.values():
        if len(group) == 1:
            merged.append(group[0])
            continue
        dupes += len(group) - 1
        # Keep the record carrying the most identifiers, and fold in any the
        # others have: the same paper under a DOI and a PMCID is one paper.
        best = max(group, key=lambda r: sum(bool(r.get(k)) for k in ("doi", "pmid", "pmcid")))
        for r in group:
            for k in ("doi", "pmid", "pmcid", "journal", "year"):
                if not best.get(k) and r.get(k):
                    best[k] = r[k]
        best["duplicate_of_n_records"] = str(len(group))
        merged.append(best)

    # --- promote language-model papers out of exclude ----------------------
    report = []
    promoted = 0
    for r in merged:
        r.setdefault("duplicate_of_n_records", "1")
        r.setdefault("rescreen_note", "")
        if r["decision"] != "exclude":
            continue
        title = r["title"]
        if STILL_OUT.search(title):
            r["rescreen_note"] = "kept out: task out of scope regardless of architecture"
            continue
        if LM_RE.search(title):
            report.append({
                "title": title, "doi": r.get("doi", ""), "pmcid": r.get("pmcid", ""),
                "was_decision": r["decision"], "was_reason": r["reason"],
                "now": "needs_fulltext",
            })
            r["decision"] = "needs_fulltext"
            r["reason"] = "rna_language_model_downstream_task_unknown"
            r["rescreen_note"] = (
                "first pass judged this on its title; whether it evaluates secondary "
                "structure is decided from the full text and the repository"
            )
            promoted += 1

    fields = list(merged[0])
    for extra in ("duplicate_of_n_records", "rescreen_note"):
        if extra not in fields:
            fields.append(extra)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for r in merged:
            w.writerows([{k: r.get(k, "") for k in fields}])

    if report:
        with open(args.report, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(report[0]), delimiter="\t")
            w.writeheader()
            w.writerows(report)

    counts: dict[str, int] = {}
    for r in merged:
        counts[r["decision"]] = counts.get(r["decision"], 0) + 1
    print(f"{len(rows)} records in, {len(merged)} papers out ({dupes} duplicate records merged)")
    print(f"{promoted} promoted from exclude to needs_fulltext")
    for k, v in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"   {k:<16}{v:>5}")


if __name__ == "__main__":
    main()
