#!/usr/bin/env python3
"""Render a PMC JATS XML article as plain text, tables included.

Tables are the point: the audited comparison numbers live in them, and we need
them verbatim.  Each table is printed as a TSV block under its label and
caption so that the numbers can be transcribed into ``docs/audits/<ID>/`` by
hand, with the original rounding preserved.

Usage:
    python scripts/literature/jats_to_text.py <PMCID|path> [--tables-only]
"""
from __future__ import annotations

import os
import pathlib
import sys
import xml.etree.ElementTree as ET

DATA_ROOT = pathlib.Path(os.environ.get("RBA5_DATA_ROOT", "/data/rba5"))


def text_of(el: ET.Element | None) -> str:
    if el is None:
        return ""
    return " ".join("".join(el.itertext()).split())


def render_table(tbl_wrap: ET.Element) -> str:
    out = []
    label = text_of(tbl_wrap.find("label"))
    caption = text_of(tbl_wrap.find("caption"))
    out.append(f"\n[[TABLE]] {label}: {caption}")
    for foot in tbl_wrap.findall(".//table-wrap-foot"):
        out.append(f"[[FOOTNOTE]] {text_of(foot)}")
    for table in tbl_wrap.findall(".//table"):
        for row in table.iter("tr"):
            cells = []
            for cell in row:
                if cell.tag in ("td", "th"):
                    span = int(cell.get("colspan", "1"))
                    cells.append(text_of(cell))
                    cells.extend([""] * (span - 1))
            out.append("\t".join(cells))
    return "\n".join(out)


def render(path: pathlib.Path, tables_only: bool = False) -> str:
    root = ET.parse(path).getroot()
    out = []
    meta = root.find(".//article-meta")
    if meta is not None and not tables_only:
        out.append("TITLE: " + text_of(meta.find(".//article-title")))
        for aid in meta.findall(".//article-id"):
            out.append(f"{aid.get('pub-id-type')}: {text_of(aid)}")
        out.append("ABSTRACT: " + text_of(meta.find(".//abstract")))
        out.append("")

    body = root.find(".//body")
    if body is None:
        return "\n".join(out) + "\n[no body]"

    def walk(el: ET.Element, depth: int = 0) -> None:
        for child in el:
            if child.tag == "sec":
                if not tables_only:
                    out.append("\n" + "#" * (depth + 2) + " " + text_of(child.find("title")))
                walk(child, depth + 1)
            elif child.tag == "table-wrap":
                out.append(render_table(child))
            elif child.tag in ("p", "list", "disp-quote"):
                nested = child.findall(".//table-wrap")
                if not tables_only:
                    out.append(text_of(child))
                for tw in nested:
                    out.append(render_table(tw))
            elif child.tag == "fig":
                out.append(f"\n[[FIGURE]] {text_of(child.find('label'))}: {text_of(child.find('caption'))}")
            elif child.tag in ("title",):
                continue
            else:
                walk(child, depth)

    walk(body)

    # Back matter often holds data-availability statements.
    back = root.find(".//back")
    if back is not None and not tables_only:
        for sec in back.findall(".//sec"):
            t = text_of(sec.find("title"))
            if any(k in t.lower() for k in ("data", "code", "availab", "supplement")):
                out.append(f"\n## [BACK] {t}\n" + " ".join(text_of(p) for p in sec.findall(".//p")))
        for note in back.findall(".//notes"):
            out.append(f"\n## [NOTES] {text_of(note)}")
    return "\n".join(out)


if __name__ == "__main__":
    arg = sys.argv[1]
    p = pathlib.Path(arg)
    if not p.exists():
        p = DATA_ROOT / "literature" / "fulltext" / f"{arg}.xml"
    print(render(p, tables_only="--tables-only" in sys.argv))
