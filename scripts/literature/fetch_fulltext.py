#!/usr/bin/env python3
"""Fetch full texts of audited papers as JATS XML from NCBI efetch (db=pmc).

Nature and PMC HTML are not reachable from this environment (login wall /
reCAPTCHA).  Europe PMC's fullTextXML endpoint returns HTTP 500.  NCBI efetch
works, so that is what we use.

Output goes to $RBA5_DATA_ROOT/literature/fulltext/<PMCID>.xml (not in git:
copyrighted).  A ledger of what was fetched is written to
docs/literature/fulltext_ledger.tsv.

Usage:
    python scripts/literature/fetch_fulltext.py resolve "<query>"   # find pmcid
    python scripts/literature/fetch_fulltext.py fetch PMC7878809 ...
    python scripts/literature/fetch_fulltext.py batch config/papers.tsv
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import pathlib
import sys
import time
import urllib.parse
import urllib.request

DATA_ROOT = pathlib.Path(os.environ.get("RBA5_DATA_ROOT", "/data/rba5"))
OUT = DATA_ROOT / "literature" / "fulltext"
REPO = pathlib.Path(__file__).resolve().parents[2]
LEDGER = REPO / "docs" / "literature" / "fulltext_ledger.tsv"

EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
# Generic client name on purpose: no personal details go to external services.
UA = "rba5-literature-fetcher/1.0"


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=120) as fh:
        return fh.read()


def resolve(query: str) -> list[dict]:
    """Look a paper up in Europe PMC and return candidate records."""
    url = f"{EPMC}?{urllib.parse.urlencode({'query': query, 'format': 'json', 'resultType': 'core', 'pageSize': 10})}"
    data = json.loads(_get(url))
    out = []
    for r in data.get("resultList", {}).get("result", []):
        out.append(
            {
                "pmid": r.get("pmid"),
                "pmcid": r.get("pmcid"),
                "doi": r.get("doi"),
                "title": r.get("title"),
                "journal": (r.get("journalInfo") or {}).get("journal", {}).get("title"),
                "year": r.get("pubYear"),
                "open_access": r.get("isOpenAccess"),
                "authors": r.get("authorString"),
            }
        )
    return out


def fetch(pmcid: str) -> pathlib.Path | None:
    """Fetch one article's JATS XML.  Returns the path, or None if unavailable."""
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / f"{pmcid}.xml"
    if dest.exists() and dest.stat().st_size > 20000:
        return dest
    url = f"{EFETCH}?{urllib.parse.urlencode({'db': 'pmc', 'id': pmcid, 'rettype': 'full', 'retmode': 'xml'})}"
    blob = _get(url)
    if b"<body" not in blob and b"<sec" not in blob:
        # PMC sometimes returns metadata only for articles whose full text is
        # not in the open-access subset.
        (OUT / f"{pmcid}.metadata-only.xml").write_bytes(blob)
        return None
    dest.write_bytes(blob)
    return dest


def ledger_append(rows: list[dict]) -> None:
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    cols = ["paper_id", "pmcid", "doi", "title", "year", "fetched_utc", "bytes", "sha256", "status"]
    exists = LEDGER.exists()
    with LEDGER.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t", extrasaction="ignore")
        if not exists:
            w.writeheader()
        for r in rows:
            w.writerow(r)


def batch(tsv: str) -> None:
    rows = list(csv.DictReader(open(tsv), delimiter="\t"))
    out = []
    for r in rows:
        pmcid = (r.get("pmcid") or "").strip()
        status = "ok"
        path = None
        if not pmcid or pmcid in {"-", "NA"}:
            status = "no_pmcid"
        else:
            try:
                path = fetch(pmcid)
                if path is None:
                    status = "metadata_only"
            except Exception as exc:  # noqa: BLE001
                status = f"error:{type(exc).__name__}"
            time.sleep(0.4)
        rec = {
            "paper_id": r.get("paper_id", ""),
            "pmcid": pmcid,
            "doi": r.get("doi", ""),
            "title": r.get("title", ""),
            "year": r.get("year", ""),
            "fetched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "bytes": path.stat().st_size if path else 0,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest() if path else "",
            "status": status,
        }
        out.append(rec)
        print(f"{rec['paper_id']}\t{pmcid}\t{status}\t{rec['bytes']}", flush=True)
    ledger_append(out)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "resolve":
        for rec in resolve(sys.argv[2]):
            print(json.dumps(rec, ensure_ascii=False))
    elif cmd == "fetch":
        for p in sys.argv[2:]:
            print(p, fetch(p))
    elif cmd == "batch":
        batch(sys.argv[2])
    else:
        raise SystemExit(__doc__)
