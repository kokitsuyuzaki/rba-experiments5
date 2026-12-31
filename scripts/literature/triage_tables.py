#!/usr/bin/env python3
"""Find which fetched papers hold a table this audit could actually enter.

Reading sixty papers one at a time to discover that most print no usable table
is the slow way to find the few that do.  This reads every fetched JATS file
and reports, per table, what an audit would need to know before opening it:

  benchmark     which of our test sets the table appears to score, taken from
                the caption and the body, never from the title alone
  anchor        whether a thermodynamic method (RNAfold, CONTRAfold, LinearFold
                and the like) appears as a row, since its published value is
                what fingerprints the paper's scoring rule.  Without one we can
                compare numbers but cannot certify that they were produced the
                same way, and the Tier D audit records that as
                not_comparable_no_anchor rather than as a result
  metric        F1 / MCC / PPV, since a table of MCC cannot take an F1 baseline
  numbers       how many numeric cells the table holds at all

A paper is a *candidate*, never a verdict: the triage reads markup, so it will
call some tables benchmarks that are not, and miss some that are.  Its job is
to order the reading, and every candidate it proposes is confirmed by hand
against the full text before anything is inserted.

Usage:
    python scripts/literature/triage_tables.py \
        --fulltext $RBA5_DATA_ROOT/literature/fulltext \
        --out docs/literature/table_triage.tsv
"""
from __future__ import annotations

import argparse
import csv
import os
import pathlib
import re
import xml.etree.ElementTree as ET

# Our test sets, and the spellings papers use for them.
BENCHMARKS = {
    "TS0": [r"\bTS0\b", r"bpRNA-?1m.{0,20}test", r"\bTS[- ]?0\b"],
    "bpRNA-new": [r"bpRNA[- ]?new", r"\bTS[- ]?hard\b"],
    "ArchiveII": [r"archive\s?ii", r"archiveii"],
    "RNAStralign": [r"rnastralign", r"rna[- ]?stralign"],
    "TS1/TS2/TS3": [r"\bTS[123]\b", r"\bPDB[- ]?TS\b"],
}
# A published thermodynamic value fingerprints the scoring rule.
ANCHORS = ["rnafold", "contrafold", "linearfold", "rnastructure", "mfold",
           "centroidfold", "unafold", "vienna", "linearpartition", "ipknot"]
METRICS = {"F1": [r"\bf1\b", r"f1[- ]score", r"f-?measure"],
           "MCC": [r"\bmcc\b", r"matthews"],
           "PPV": [r"\bppv\b", r"precision"],
           "sensitivity": [r"\bsen(s|sitivity)\b", r"\brecall\b"]}


def text_of(el) -> str:
    return " ".join(el.itertext())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fulltext",
                    default=os.path.join(os.environ.get("RBA5_DATA_ROOT", "/data/rba5"),
                                         "literature", "fulltext"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    files = sorted(pathlib.Path(args.fulltext).glob("*.xml"))
    print(f"{len(files)} fetched full texts\n")

    rows = []
    for f in files:
        try:
            root = ET.parse(f).getroot()
        except ET.ParseError as exc:
            rows.append({"pmcid": f.stem, "table": "", "benchmark": "",
                         "anchor": "", "metrics": "", "n_numbers": "",
                         "caption": f"unparseable: {exc}"})
            continue
        body = text_of(root).lower()
        tables = root.findall(".//table-wrap")
        if not tables:
            rows.append({"pmcid": f.stem, "table": "none", "benchmark": "",
                         "anchor": "", "metrics": "", "n_numbers": 0,
                         "caption": "no table-wrap in the JATS (figures only, "
                                    "or tables supplied as images)"})
            continue
        for t in tables:
            label = text_of(t.find("label")) if t.find("label") is not None else ""
            cap = " ".join(text_of(t.find("caption")).split()) if t.find("caption") is not None else ""
            tbl = text_of(t).lower()
            # The caption names the table's own benchmark; the body only tells
            # us the paper touches it somewhere, so the caption wins and the
            # body is a fallback marked as such.
            hits = [b for b, pats in BENCHMARKS.items()
                    if any(re.search(p, cap + " " + tbl, re.I) for p in pats)]
            if not hits:
                hits = [b + "?" for b, pats in BENCHMARKS.items()
                        if any(re.search(p, body, re.I) for p in pats)]
            anchors = sorted({a for a in ANCHORS if a in tbl})
            metrics = sorted({m for m, pats in METRICS.items()
                              if any(re.search(p, tbl, re.I) for p in pats)})
            nums = len(re.findall(r"0\.\d{2,}", tbl))
            rows.append({
                "pmcid": f.stem, "table": label or "(unlabelled)",
                "benchmark": ";".join(hits), "anchor": ";".join(anchors),
                "metrics": ";".join(metrics), "n_numbers": nums,
                "caption": cap[:160],
            })

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)

    # Rank what to read: a table on one of our benchmarks, with a
    # thermodynamic anchor and F1, is the only kind we can enter directly.
    def tier(r) -> str:
        if not r["benchmark"] or r["n_numbers"] == 0:
            return "no"
        certain = any(not b.endswith("?") for b in r["benchmark"].split(";"))
        if certain and r["anchor"] and "F1" in r["metrics"]:
            return "read first: our benchmark, an anchor, and F1"
        if certain and r["anchor"]:
            return "read: our benchmark and an anchor, other metric"
        if certain:
            return "read: our benchmark, no anchor in the table"
        return "maybe: benchmark named only in the body"

    buckets: dict[str, list] = {}
    for r in rows:
        buckets.setdefault(tier(r), []).append(r)
    for k in sorted(buckets, key=lambda k: (k == "no", k)):
        v = buckets[k]
        papers = len({r["pmcid"] for r in v})
        print(f"{k}: {len(v)} table(s) in {papers} paper(s)")
        if k.startswith("read first"):
            for r in v:
                print(f"    {r['pmcid']:<14}{r['table']:<10}{r['benchmark']:<14}"
                      f"{r['anchor']}")
    print(f"\nwrote {out}")
    print("Every candidate is confirmed by hand against the full text before "
          "anything is inserted; this orders the reading, it does not decide.")


if __name__ == "__main__":
    main()
