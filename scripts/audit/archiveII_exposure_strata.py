#!/usr/bin/env python3
"""Score ArchiveII separately on the part already in training and the part not.

The exposure counts say that 203 of UFold's 393 test sequences occur verbatim
in the training split and 170 with an identical reference structure.  Scoring
the two parts separately is what turns that from a fact sitting beside the
accuracy into a decomposition of it: how much of the headline comes from the
sequences a copy can reproduce exactly, and what is left over where it cannot.

Nothing here says any model memorised anything.  Exposure is a property of the
benchmark, which several papers inherit from each other; what the split shows
is where each method's score is earned.

Writes results/tables/archiveII_exposure_strata.tsv.
"""
from __future__ import annotations

import argparse
import csv
import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from rba5 import datasets as ds  # noqa: E402
from rba5.stats import paired_difference  # noqa: E402

EPS = 1e-11  # UFold's own evaluate_exact_new uses this; we match it
STRATA = ["same sequence and structure", "same sequence only", "not in training"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="archiveII")
    ap.add_argument("--train", default="RNAStrAlign600-train")
    ap.add_argument("--subset", default="/data/rba5/raw/ufold_gdrive/archiveII_ufold_ids.txt")
    ap.add_argument("--model-result", default="/data/rba5/rerun/ufold/ArchiveII.tsv")
    ap.add_argument("--model-name", default="UFold")
    ap.add_argument("--predictions",
                    default="results/predictions/archiveII_from_RNAStrAlign.tsv.gz")
    ap.add_argument("--out", default="results/tables/archiveII_exposure_strata.tsv")
    args = ap.parse_args()

    ids = [l.strip() for l in open(args.subset) if l.strip()]
    test, train = ds.load(args.test), ds.load(args.train)
    by_seq: dict[str, list[str]] = {}
    for k, v in train.items():
        by_seq.setdefault(v.seq, []).append(k)

    stratum = {}
    for i in ids:
        twins = by_seq.get(test[i].seq, [])
        stratum[i] = ("same sequence and structure"
                      if twins and any(train[t].pairs == test[i].pairs for t in twins)
                      else "same sequence only" if twins else "not in training")

    m = pd.read_csv(args.model_result, sep="\t")
    m["rna_id"] = m.rna_id.str.replace(r"\.(ct|bpseq)$", "", regex=True)
    model = dict(zip(m.rna_id, m.f1))

    d = pd.read_csv(args.predictions, sep="\t")
    d = d[d.rna_id.isin(model)].copy()
    d["f1"] = (2 * d.tp_exact + EPS) / (2 * d.tp_exact + d.fp_exact + d.fn_exact + EPS)
    # ArchiveII names its own family in the identifier prefix
    families = {i: i.split("_")[0] for i in ids}

    arms = [("B1f_transfer_filtered", "1-NN transfer"),
            ("B3_retrieval_or_fold", "retrieval or fold"),
            ("B0_RNAfold", "RNAfold")]
    rows = []
    for s in STRATA:
        sub = {i for i in ids if stratum[i] == s}
        if not sub:
            continue
        mm = {k: v for k, v in model.items() if k in sub}
        row = {"exposure": s, "n": len(sub), "n_families": len({families[i] for i in sub}),
               args.model_name: round(sum(mm.values()) / len(mm), 4)}
        for method, label in arms:
            v = d[(d.method == method) & d.rna_id.isin(sub)]
            row[label] = round(v.f1.mean(), 4)
            if method != "B0_RNAfold":
                r = paired_difference(mm, dict(zip(v.rna_id, v.f1)), families)
                row[f"{args.model_name} - {label}"] = round(r["diff"], 4)
                row[f"{label} CI"] = f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]"
        rows.append(row)

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
