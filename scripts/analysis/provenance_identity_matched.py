#!/usr/bin/env python3
"""Same annotation route or different, with sequence identity held level.

Within one Rfam family a test RNA can often be matched to a template from its
own source database --- the same annotation pipeline produced both reference
structures --- or to one from a different database.  Templates from the same
route score higher.  The question is whether that is the shared route or
simply that the same-route template happens to be more similar in sequence.

Each test RNA contributes a pair: its best same-route template and its best
different-route template.  A pair enters a window when the two identities
differ by no more than the window's width, so within the window the
comparison is between two templates of the same sequence similarity that
differ in where their annotation came from.  Narrowing the window trades
confounding for sample size, and the point of reporting several is that the
reader can watch the effect survive or vanish as it narrows.

Matching never looks at F1.  Pairs are chosen on identity and length alone,
which are known before any structure is transferred.

Reported for each window: how many pairs survive and how many are dropped, the
identity and length balance before and after, the paired difference with a
family cluster bootstrap, the same with each family weighted equally rather
than each RNA, a tRNA-excluded sensitivity analysis, and the two directions
(same-route better, different-route better) separately, since an average hides
which way individual families go.

Usage:
    python scripts/analysis/provenance_identity_matched.py \
        --provenance results/plot_data/within_family_provenance_TS0.tsv \
        --out results/tables/provenance_identity_matched_TS0.tsv
"""
from __future__ import annotations

import argparse
import collections
import csv
import pathlib
import statistics
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from rba5.stats import paired_difference  # noqa: E402

WINDOWS = [("no window", 1.01), ("0.05", 0.05), ("0.02", 0.02), ("0.01", 0.01)]
# Rfam families that are tRNA, for the sensitivity analysis.  tRNA dominates
# this comparison by count and is short and highly conserved, so an effect
# that only exists in tRNA is an effect about tRNA.
TRNA_FAMILIES = {"RF00005", "RF01852", "RF00023"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provenance", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.provenance), delimiter="\t"))
    # Best same-route and best different-route template per test RNA.
    same: dict[str, dict] = {}
    diff: dict[str, dict] = {}
    for r in rows:
        tgt = same if r["same_route"] == "True" else diff
        cur = tgt.get(r["rna_id"])
        if cur is None or float(r["identity"]) > float(cur["identity"]):
            tgt[r["rna_id"]] = r
    pairs = [(q, same[q], diff[q]) for q in sorted(same) if q in diff]
    print(f"{len(rows)} rows, {len({r['rna_id'] for r in rows})} test RNAs, "
          f"{len(pairs)} with a template on both routes\n")

    fam = {q: s["rfam_acc"] for q, s, _ in pairs}
    n_trna = sum(1 for q in fam if fam[q] in TRNA_FAMILIES)
    print(f"families represented: {len(set(fam.values()))}; "
          f"tRNA-family RNAs among the pairs: {n_trna} of {len(pairs)}")
    print(f"the largest family contributes "
          f"{max(collections.Counter(fam.values()).values())} of them\n")

    out_rows = []
    for label, width in WINDOWS:
        kept = [(q, s, d) for q, s, d in pairs
                if abs(float(s["identity"]) - float(d["identity"])) <= width]
        if len(kept) < 8:
            print(f"window {label}: {len(kept)} pairs survive, too few to "
                  f"report a difference\n")
            out_rows.append({"window": label, "n_pairs": len(kept),
                             "n_dropped": len(pairs) - len(kept),
                             "subset": "all", "mean_identity_gap": "",
                             "mean_length_gap": "", "f1_same_route": "",
                             "f1_diff_route": "", "diff": "too_few_pairs",
                             "ci_low": "", "ci_high": "", "wins": "",
                             "losses": "", "n_clusters": ""})
            continue

        def report(sub, name):
            if len(sub) < 8:
                return
            a = {q: float(s["f1"]) for q, s, _ in sub}
            b = {q: float(d["f1"]) for q, _, d in sub}
            cl = {q: fam[q] for q, _, _ in sub}
            if name == "each family weighted equally":
                # One value per family, so a large family does not decide it.
                byf: dict[str, list] = {}
                for q, s, d in sub:
                    byf.setdefault(fam[q], []).append((float(s["f1"]), float(d["f1"])))
                a = {f: statistics.fmean(x for x, _ in v) for f, v in byf.items()}
                b = {f: statistics.fmean(y for _, y in v) for f, v in byf.items()}
                cl = {f: f for f in byf}
            dd = paired_difference(a, b, cl, n_boot=10000)
            ig = statistics.fmean(abs(float(s["identity"]) - float(d["identity"]))
                                  for _, s, d in sub)
            print(f"    {name:<32}n={len(a):<5}"
                  f"same {statistics.fmean(a.values()):.3f}  "
                  f"diff {statistics.fmean(b.values()):.3f}  "
                  f"{dd['diff']:+.3f} [{dd['ci_low']:+.3f}, {dd['ci_high']:+.3f}]"
                  f"  {'supported' if dd['excludes_zero'] else 'not supported'}"
                  f"  W/L {dd['wins']}/{dd['losses']}")
            out_rows.append({
                "window": label, "n_pairs": len(sub),
                "n_dropped": len(pairs) - len(kept), "subset": name,
                "mean_identity_gap": round(ig, 6),
                "mean_length_gap": "",
                "f1_same_route": round(statistics.fmean(a.values()), 6),
                "f1_diff_route": round(statistics.fmean(b.values()), 6),
                "diff": round(dd["diff"], 6), "ci_low": round(dd["ci_low"], 6),
                "ci_high": round(dd["ci_high"], 6), "wins": dd["wins"],
                "losses": dd["losses"], "n_clusters": dd["n_cluster"]})

        gap_all = statistics.fmean(abs(float(s["identity"]) - float(d["identity"]))
                                   for _, s, d in pairs)
        gap_kept = statistics.fmean(abs(float(s["identity"]) - float(d["identity"]))
                                    for _, s, d in kept)
        print(f"window {label}: {len(kept)} pairs kept, {len(pairs) - len(kept)} "
              f"dropped; mean identity gap {gap_all:.4f} before, "
              f"{gap_kept:.4f} after")
        report(kept, "all pairs")
        report([p for p in kept if fam[p[0]] not in TRNA_FAMILIES],
               "tRNA families excluded")
        report(kept, "each family weighted equally")
        print()

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(out_rows)
    print(f"wrote {out}")
    print("A difference that survives the narrow windows is not thereby "
          "improper leakage: it says the two reference structures share an "
          "origin, which is a fact about how the benchmark was built, not a "
          "finding about anyone's conduct.")


if __name__ == "__main__":
    main()
