#!/usr/bin/env python
"""Check that colours used together in one figure can be told apart.

Produces no figures.  For each figure script it collects the house colours
that script names, then measures every pair in OKLab, under normal vision
and under simulated deuteranopia, protanopia and tritanopia, and reports the
pairs that fall below the thresholds.

Why compute it: figure 8 drew the house orange against the house red for two
nested bars and looked fine, while the pair measures OKLab dE 9.4 at normal
vision --- below the 15 floor, so full-colour readers struggle --- and 3.2 to
4.2 under the three CVD simulations, well below the 6 floor.  Nothing in the
build or in a glance at the PNG catches that.

A flagged pair is not automatically a bug.  It is legal when a second
encoding carries the same distinction: position in separate panels, a shape
that differs, or a direct label.  The script therefore reports rather than
fails, except for pairs below the normal-vision floor, which no secondary
encoding excuses.

Usage::

    python scripts/figures/check_figure_colours.py
"""
from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from rba5 import viz  # noqa: E402

NORMAL_FLOOR = 15.0   # below this, full-colour readers cannot separate the pair
CVD_TARGET = 8.0
CVD_FLOOR = 6.0

#: Brettel/Vienot-style dichromat simulations, applied in linear sRGB.
SIM = {
    "deuteranopia": [[0.625, 0.375, 0.0], [0.70, 0.30, 0.0], [0.0, 0.30, 0.70]],
    "protanopia": [[0.567, 0.433, 0.0], [0.558, 0.442, 0.0], [0.0, 0.242, 0.758]],
    "tritanopia": [[0.95, 0.05, 0.0], [0.0, 0.433, 0.567], [0.0, 0.475, 0.525]],
}

#: Pairs that clear the normal-vision floor but not the CVD target, and are
#: accepted because a second encoding carries the distinction.  Keyed by
#: (figure script, colour a, colour b) so that accepting a pair in one figure
#: does not quietly accept it in another, where the second encoding may be
#: absent.  Each reason names the encoding, so it can be checked against the
#: figure rather than taken on trust.
ACCEPTED: dict[tuple[str, str, str], str] = {
    ("figure3_claim_audit.py", "role.fold", "role.model"):
        "each series also has its own marker shape (s, ^, D) and a legend",
    ("figure4_similarity.py", "role.fold", "role.model"):
        "each series also has its own marker shape (o, s, ^, D) and a legend",
    ("figure6_pair_decomposition.py", "role.model", "series.aqua"):
        "each series also has its own marker shape (o, s, *) and a legend",
    ("figure7_augmentation.py", "series.aqua", "series.blue"):
        "a diagram: every box carries its name as text inside it",
    ("figure12_bands.py", "series.aqua", "series.blue"):
        "panel A carries a legend, panel B names every method on its y axis "
        "and prints its value, so no series is identified by colour alone",
    ("figure9_split_change.py", "role.fold", "role.model"):
        "each method is named directly beside its line, and again on the "
        "right panel's y axis",
}


def _srgb_to_linear(c: float) -> float:
    c /= 255
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def to_linear(hexcolour: str) -> list[float]:
    h = hexcolour.lstrip("#")
    return [_srgb_to_linear(int(h[i:i + 2], 16)) for i in (0, 2, 4)]


def oklab(rgb: list[float]) -> tuple[float, float, float]:
    r, g, b = rgb
    l = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b) ** (1 / 3)
    m = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b) ** (1 / 3)
    s = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b) ** (1 / 3)
    return (0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
            1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
            0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s)


def simulate(matrix: list[list[float]], rgb: list[float]) -> list[float]:
    return [sum(matrix[i][j] * rgb[j] for j in range(3)) for i in range(3)]


def delta_e(a: list[float], b: list[float]) -> float:
    A, B = oklab(a), oklab(b)
    return 100 * sum((A[i] - B[i]) ** 2 for i in range(3)) ** 0.5


def colours_in(path: pathlib.Path) -> dict[str, str]:
    """Every house colour the script names, keyed by how it names it."""
    text = path.read_text()
    found: dict[str, str] = {}
    # Both spellings: ``viz.SERIES["orange"]`` and the bare ``SERIES["orange"]``
    # that most of the figures use after a ``from rba5.viz import SERIES``.
    # Matching only the qualified form silently passed seven figures.
    for m in re.finditer(r'(?:viz\.)?\b(SERIES|ROLE)\["([a-z_]+)"\]', text):
        table = viz.SERIES if m.group(1) == "SERIES" else viz.ROLE
        if m.group(2) not in table:
            continue
        found[f"{m.group(1).lower()}.{m.group(2)}"] = table[m.group(2)]
    # Literal hex assigned to a module constant, as figure 8 does.
    for m in re.finditer(r'^([A-Z][A-Z_]*) = "(#[0-9a-fA-F]{6})"', text, re.M):
        found[m.group(1).lower()] = m.group(2)
    # Drop greys: they are ink, not series identity.
    return {k: v for k, v in found.items()
            if v.lower() not in (viz.INK.lower(), viz.INK_SECONDARY.lower(),
                                 viz.GRID.lower())}


def main() -> int:
    hard = 0
    soft = 0
    scripts = sorted((ROOT / "scripts" / "figures").glob("figure*.py"))
    # figure 10 is built by the script that computes its matrix, which lives
    # with the audits rather than with the figures.
    scripts.append(ROOT / "scripts" / "audit" / "benchmark_overlap.py")
    for script in scripts:
        found = colours_in(script)
        if len(found) < 2:
            continue
        names = sorted(found)
        flagged: list[str] = []
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                if found[a].lower() == found[b].lower():
                    continue
                la, lb = to_linear(found[a]), to_linear(found[b])
                normal = delta_e(la, lb)
                worst = min(delta_e(simulate(m, la), simulate(m, lb))
                            for m in SIM.values())
                key = (script.name, *sorted((a, b)))
                if normal < NORMAL_FLOOR:
                    hard += 1
                    flagged.append(f"      FAIL {a} vs {b}: normal {normal:.1f} "
                                   f"< {NORMAL_FLOOR}, worst CVD {worst:.1f}")
                elif worst < CVD_TARGET:
                    if key in ACCEPTED:
                        flagged.append(f"      ok   {a} vs {b}: CVD {worst:.1f}, "
                                       f"accepted -- {ACCEPTED[key]}")
                    else:
                        soft += 1
                        level = "WARN" if worst < CVD_FLOOR else "note"
                        floor = CVD_FLOOR if worst < CVD_FLOOR else CVD_TARGET
                        flagged.append(f"      {level} {a} vs {b}: worst CVD "
                                       f"{worst:.1f} < {floor}")
        status = "FAIL" if any("FAIL" in f for f in flagged) else (
            "WARN" if any("WARN" in f or "note" in f for f in flagged) else "ok")
        print(f"  {status:<5} {script.name} ({len(found)} colours)")
        for f in flagged:
            print(f)

    print()
    if hard:
        print(f"{hard} pair(s) below the normal-vision floor. No secondary "
              "encoding excuses these; re-step them.")
        return 1
    if soft:
        print(f"{soft} pair(s) flagged for colour-vision deficiency. Each is "
              "legal only if a second encoding carries the distinction --- "
              "panel position, mark shape or a direct label. Record the reason "
              "in ACCEPTED once checked.")
        return 0
    print("every pair of colours used together separates at normal vision and "
          "under all three dichromat simulations")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
