#!/usr/bin/env python3
"""Systematic candidate search for RBA5 (Phase 2).

Queries Europe PMC with (a) a set of topic queries and (b) one query per named
candidate method, logs every query and every hit, and writes:

  docs/literature/search_log.tsv       one row per query (date, query, n_hits)
  docs/literature/candidates_raw.tsv   one row per unique record

Screening decisions are made separately and recorded in
docs/literature/screening.tsv, so this file stays a pure record of the search.
"""
from __future__ import annotations

import csv
import json
import pathlib
import sys
import time
import urllib.parse
import urllib.request

EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
UA = "rba5-literature-fetcher/1.0"
REPO = pathlib.Path(__file__).resolve().parents[2]
LIT = REPO / "docs" / "literature"

TOPIC_QUERIES = [
    'TITLE:"RNA secondary structure" AND TITLE:"deep learning"',
    'TITLE:"RNA secondary structure prediction"',
    '(TITLE:"RNA secondary structure") AND (ABSTRACT:"neural network" OR ABSTRACT:"transformer" OR ABSTRACT:"language model")',
    'ABSTRACT:"RNA secondary structure prediction" AND ABSTRACT:"generalization"',
    'ABSTRACT:"RNA secondary structure" AND ABSTRACT:"cross-family"',
    'ABSTRACT:"RNA secondary structure" AND ABSTRACT:"inter-family"',
    'ABSTRACT:"RNA language model"',
    'ABSTRACT:"RNA foundation model"',
    'ABSTRACT:"RNA secondary structure" AND ABSTRACT:"data leakage"',
    'ABSTRACT:"RNA secondary structure" AND ABSTRACT:"homology" AND ABSTRACT:"benchmark"',
    'ABSTRACT:"bpRNA" AND ABSTRACT:"secondary structure"',
    'ABSTRACT:"ArchiveII"',
    'ABSTRACT:"RNAStrAlign"',
    'TITLE:"template-based" AND TITLE:"RNA"',
]

METHODS = [
    "CONTRAfold", "ContextFold", "CentroidFold", "MXfold", "MXfold2", "EternaFold",
    "SPOT-RNA", "SPOT-RNA2", "E2Efold", "UFold", "UFold-X", "RNAformer",
    "SeqFold2D", "sincFold", "REDfold", "ATTfold", "DMfold", "2dRNA", "KnotFold",
    "BPfold", "PriFold", "RNA-FM", "RNAErnie", "ERNIE-RNA", "RiNALMo", "Uni-RNA",
    "RNA-MSM", "RNAcentral", "RNAstructure", "LinearFold", "Mfold", "SimFold",
    "ProbKnot", "IPknot", "pKiss", "TORNADO", "RNAfold", "RNAalifold",
    "Eternafold", "MARS", "CDPfold", "RNA-par", "RFold", "DEBFold", "Vfold",
]


def _get(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=120) as fh:
        return json.loads(fh.read())


def search(query: str, page_size: int = 50) -> list[dict]:
    url = f"{EPMC}?{urllib.parse.urlencode({'query': query, 'format': 'json', 'resultType': 'core', 'pageSize': page_size})}"
    data = _get(url)
    hits = data.get("resultList", {}).get("result", [])
    return hits, data.get("hitCount", len(hits))


def main() -> None:
    LIT.mkdir(parents=True, exist_ok=True)
    today = time.strftime("%Y-%m-%d", time.gmtime())
    log_rows, records = [], {}

    queries = [("topic", q) for q in TOPIC_QUERIES]
    queries += [("method", f'(TITLE:"{m}" OR ABSTRACT:"{m}") AND (ABSTRACT:"RNA")') for m in METHODS]

    for kind, q in queries:
        try:
            hits, total = search(q)
        except Exception as exc:  # noqa: BLE001
            log_rows.append({"date": today, "kind": kind, "query": q, "hit_count": "error", "returned": f"{type(exc).__name__}"})
            print(f"ERROR {q}: {exc}", file=sys.stderr)
            continue
        log_rows.append({"date": today, "kind": kind, "query": q, "hit_count": total, "returned": len(hits)})
        print(f"{kind}\t{total}\t{q}", flush=True)
        for r in hits:
            key = r.get("doi") or r.get("id")
            if key in records:
                records[key]["found_by"] += f";{q}"
                continue
            records[key] = {
                "key": key,
                "pmid": r.get("pmid", ""),
                "pmcid": r.get("pmcid", ""),
                "doi": r.get("doi", ""),
                "title": (r.get("title") or "").replace("\t", " ").strip(),
                "year": r.get("pubYear", ""),
                "journal": (r.get("journalInfo") or {}).get("journal", {}).get("title", ""),
                "authors": (r.get("authorString") or "")[:200],
                "open_access": r.get("isOpenAccess", ""),
                "cited_by": r.get("citedByCount", ""),
                "found_by": q,
            }
        time.sleep(0.34)

    with (LIT / "search_log.tsv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["date", "kind", "query", "hit_count", "returned"], delimiter="\t")
        w.writeheader()
        w.writerows(log_rows)

    cols = ["key", "pmid", "pmcid", "doi", "title", "year", "journal", "authors", "open_access", "cited_by", "found_by"]
    with (LIT / "candidates_raw.tsv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for r in sorted(records.values(), key=lambda x: (x["year"] or "0"), reverse=True):
            w.writerows([r])
    print(f"\n{len(records)} unique records, {len(log_rows)} queries", file=sys.stderr)


if __name__ == "__main__":
    main()
