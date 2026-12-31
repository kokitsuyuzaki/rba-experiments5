#!/usr/bin/env python3
"""Screen the raw candidate pool against the inclusion criteria.

The plan asks for at least 30 papers surveyed without loosening the criteria,
so the screen has to be recorded rather than described: every candidate gets
a decision and a reason, and the reasons are a fixed vocabulary, so the count
of what survived is reproducible and the count of what did not is auditable.

Criteria, from docs/analysis_plan.md:
  include  a method paper, a benchmark paper or a critique of benchmarking,
           for RNA *secondary* structure, that reports a quantitative
           comparison we could in principle reconstruct
  exclude  3D structure prediction; sequence design; RNA-protein or
           RNA-RNA interaction; expression, modification or variant
           prediction; a language model with no secondary-structure
           evaluation; a review with no new numbers; not about RNA at all

Writes docs/literature/screening.tsv.  Decisions are made from title,
abstract keywords and journal only; a paper marked `include` is a candidate
for reading, not a paper we have read.
"""
from __future__ import annotations

import argparse
import csv
import pathlib
import re

# Each rule is (reason code, regex over the lowercased title).  Order matters:
# the first match wins, so the most specific exclusions come first.
EXCLUDE = [
    ("tertiary", r"\b(3d|three-dimensional|tertiary)\b.*\bstructure|rna 3d|"
                 r"\bcryo-?em\b|\bcrystal structure\b"),
    ("design", r"\b(rna|sequence) design\b|\binverse folding\b|\baptamer\b|"
               r"\briboswitch design\b|\bguide rna design\b|\bsirna design\b"),
    ("interaction", r"\brna-protein\b|\bprotein-rna\b|\brna-rna interaction\b|"
                    r"\bbinding site\b|\brbp\b"),
    ("other_task", r"\bgene expression\b|\bm6a\b|\bmodification site\b|"
                   r"\bvariant (effect|prediction)\b|\bsynonymous mutation\b|"
                   r"\bsubcellular localization\b|\bcoding potential\b|"
                   r"\bncrna classif|\bmirna target\b|\bsplic"),
    ("not_rna", r"\bprotein structure prediction\b|\bdna\b.*\bmethylation\b"),
    ("review", r"\b(review|survey|perspective|mini-?review)\b"),
]
INCLUDE = re.compile(
    r"\brna\b.*\bsecondary structure\b|\bsecondary structure\b.*\brna\b|"
    r"\brna\b.*\b(fold(ing)?|base ?pair)\b|\bbase ?pair(ing)? probabilit",
)
# A language model paper counts only if the title promises structure
LM = re.compile(r"\b(language model|foundation model|pre-?train|embedding|bert|"
                r"transformer)\b")


def decide(title: str) -> tuple[str, str]:
    t = title.lower()
    for reason, pattern in EXCLUDE:
        if re.search(pattern, t):
            return "exclude", reason
    if INCLUDE.search(t):
        return "include", "secondary_structure"
    if LM.search(t):
        return "exclude", "lm_without_structure_in_title"
    return "exclude", "off_topic"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", default="docs/literature/candidates_raw.tsv")
    ap.add_argument("--fulltext-dir", default="/data/rba5/literature/fulltext")
    ap.add_argument("--out", default="docs/literature/screening.tsv")
    args = ap.parse_args()

    have = {p.stem for p in pathlib.Path(args.fulltext_dir).glob("*.xml")}
    rows, seen = [], set()
    with open(args.candidates) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            key = (r.get("doi") or r.get("pmid") or r["title"]).strip().lower()
            if key in seen:
                continue
            seen.add(key)
            decision, reason = decide(r["title"])
            rows.append({
                "key": r["key"], "doi": r.get("doi", ""), "pmid": r.get("pmid", ""),
                "pmcid": r.get("pmcid", ""), "year": r.get("year", ""),
                "journal": r.get("journal", ""), "title": r["title"],
                "decision": decision, "reason": reason,
                "fulltext_retrieved": "Y" if r.get("pmcid", "") in have else "N",
            })

    out = pathlib.Path(args.out)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)

    inc = [r for r in rows if r["decision"] == "include"]
    print(f"{len(rows)} unique candidates -> {len(inc)} included, "
          f"{len(rows) - len(inc)} excluded")
    from collections import Counter
    for reason, n in Counter(r["reason"] for r in rows
                             if r["decision"] == "exclude").most_common():
        print(f"  excluded, {reason}: {n}")
    print(f"  full text retrieved for {sum(r['fulltext_retrieved'] == 'Y' for r in inc)}"
          f" of the included")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
