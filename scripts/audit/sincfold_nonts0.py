#!/usr/bin/env python
"""Tier C audit of sincFold's non-TS0 evaluations (Bugnon et al. 2024).

Repository https://github.com/sinc-lab/sincFold at commit
8916bfbf05072e8bad038af4d72c5d4ec3f3180d publishes per-sequence predictions
for several methods at once, which makes three further settings auditable
without running anybody's model:

============================  =======  ========================================
setting                       methods  note
============================  =======  ========================================
ArchiveII sequence-wise CV    12       split files byte-identical to
                                       rna-llm-folding's, so B1f is reused
ArchiveII family-wise CV       6       likewise
RNAstralign 5-fold CV         12       a genuinely different test set
============================  =======  ========================================

Independence
------------
sincFold's ``data/ArchiveII_splits.csv`` and rna-llm-folding's
``data/ArchiveII_kfold_splits.csv`` were compared row by row and are
identical, as are the sequences and the reference pair lists.  So the two
papers' ArchiveII evaluations are the **same test set under the same split**,
and the nineteen method columns they jointly provide are nineteen methods on
one benchmark, not two benchmarks.  The registry records this; the paper
counts distinct test sets separately from audited papers precisely so that
this cannot be passed off as replication.

sincFold's RNAstralign predictions contain each id twice for sincFold itself
(45,222 rows for 22,611 RNAs).  The two copies carry identical foldings for
all 22,611, so they are an artifact of how the file was assembled, and this
script deduplicates on ``(id, method)`` and says how many rows it dropped.

Scoring is sincFold's own ``f1_strict``, reached through
:mod:`rba5.rnallm`, whose copy is verbatim.

Usage::

    python scripts/audit/sincfold_nonts0.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from rba5 import rnallm  # noqa: E402

PRED = ROOT / "results" / "predictions" / "rnallm"
OUT = ROOT / "results" / "tables" / "sincfold"

#: Published prediction files and the reference data they score against.
#: ``b1f_from`` names the setting whose 1-NN run supplies B1f.
#:
#: Amendment A-21.  This used to point the two ArchiveII settings at
#: rna-llm-folding's runs, on the grounds that the split files are the same.
#: They are --- fold, partition and id agree row for row --- but the training
#: *rule* is not: sincFold fits on ``train`` alone and rna-llm-folding on
#: ``partition != "test"``.  The sequence-wise setting therefore has its own
#: run now, with the validation partition out of the template pool; 391 of
#: the 3,864 test RNAs had been served a template sincFold never trained on.
#: The family-wise split has no valid partition, so there the two rules agree
#: and the shared run is still correct.
FILES = {
    "sincfold_ArchiveII_seqwise": {
        "results": "results/ArchiveII.csv",
        "dataset": "ArchiveII",
        "b1f_from": "sincfold_ArchiveII_seqwise",
        "note": "same split as rna-llm-folding ArchiveII_kfold, "
                "but trained on the train partition alone",
    },
    "sincfold_ArchiveII_famwise": {
        "results": "results/ArchiveII_famfold.csv",
        "dataset": "ArchiveII",
        "b1f_from": "ArchiveII_famfold",
        "note": "same split as rna-llm-folding ArchiveII_famfold; "
                "that split has no valid partition, so both papers' "
                "training rules select the same set",
    },
    "sincfold_RNAstralign": {
        "results": "results/RNAstralign.csv",
        "dataset": "RNAstralign",
        "b1f_from": "RNAstralign_kfold",
        "note": "sincFold's own 5-fold CV; a distinct test set",
    },
}


#: The ``dotbracket_format`` lists declared in ``results/summary.ipynb``.
#: They differ from cell to cell -- the ArchiveII cell treats RNAfold and
#: ProbKnot as pair lists while the RNAstralign cell treats ProbKnot as
#: dot-bracket -- so rather than trust one list, this script detects the
#: format from the cell's own content and then checks the detection against
#: the list the notebook declares for that file.  A disagreement is reported,
#: not silently resolved.
DECLARED_DOTBRACKET = {
    "sincfold_ArchiveII_seqwise": {
        "IPknot", "RNAstructure", "REDfold", "LinearFold-C", "LinearFold-V",
        "LinearPartition-C", "LinearPartition-V", "MXfold2",
    },
    "sincfold_ArchiveII_famwise": {
        "RNAstructure", "LinearFold", "REDfold", "LinearFold-C", "LinearFold-V",
        "LinearPartition-C", "LinearPartition-V", "MXfold2",
    },
    "sincfold_RNAstralign": {
        "IPknot", "ProbKnot", "RNAstructure", "LinearFold", "REDfold",
        "LinearFold-C", "LinearFold-V", "LinearPartition-C", "LinearPartition-V",
        "MXfold2",
    },
}


def parse_prediction(cell: str):
    """Pairs from a published ``folding`` cell, whichever format it uses.

    Returns ``None`` when the dot-bracket parser rejects the string.  The
    published notebook wraps its scoring in a bare ``try/except`` that prints
    and then returns whatever ``f1`` held from the previous row, so a parse
    failure there silently scores the wrong value; here it is counted.
    """
    text = str(cell).strip()
    # Detect by trying to parse, not by the first character: IPknot writes
    # pseudoknots as square brackets, so a dot-bracket string can itself
    # begin with "[" and would be mistaken for a JSON pair list.  A pair list
    # always parses as JSON and a dot-bracket string never does.
    try:
        return [list(p) for p in rnallm.as_pairs(text)], "pairs"
    except (ValueError, TypeError):
        pass
    bp = rnallm.dot2bp(text)
    if bp is False:
        return None, "dotbracket"
    return bp, "dotbracket"


def load_published(key: str) -> pd.DataFrame:
    cfg = FILES[key]
    df = pd.read_csv(rnallm.repo_root("sincFold") / cfg["results"])
    before = len(df)
    df = df.drop_duplicates(subset=["id", "method"], keep="first")
    dropped = before - len(df)
    if dropped:
        print(f"  dropped {dropped} duplicate (id, method) rows of {before}")
    return df


def b1f_scores(setting: str) -> dict[str, float]:
    """Per-RNA B1f F1 from the 1-NN runs, pooled over folds."""
    out: dict[str, float] = {}
    for fold in rnallm.SETTINGS[setting]["folds"]:
        tag = setting + ("" if fold is None else f"_{fold}")
        p = PRED / f"{tag}.tsv.gz"
        if not p.exists():
            continue
        d = pd.read_csv(p, sep="\t")
        d = d[d.method == "B1f"]
        out.update(dict(zip(d.rna_id, d.f1)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", nargs="*", default=list(FILES))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    rows = []
    for key in args.keys:
        cfg = FILES[key]
        print(f"\n=== {key} ({cfg['note']}) ===")
        pub = load_published(key)
        ref = rnallm.load_sequences(cfg["dataset"], "sincFold")

        per_seq = []
        fmt_seen: dict[str, set[str]] = {}
        unparsed: dict[str, int] = {}
        for method, g in pub.groupby("method"):
            for rid, fold in zip(g.id, g.folding):
                if rid not in ref.index:
                    continue
                pred, fmt = parse_prediction(fold)
                fmt_seen.setdefault(method, set()).add(fmt)
                if pred is None:
                    unparsed[method] = unparsed.get(method, 0) + 1
                    continue
                recall, precision, f1 = rnallm.f1_strict(
                    rnallm.as_pairs(ref.base_pairs.loc[rid]), pred
                )
                per_seq.append({"rna_id": rid, "method": method, "f1": f1,
                                "family": rid.split("_")[0]})

        # Does the detected format agree with what the notebook declares?
        declared = DECLARED_DOTBRACKET.get(key, set())
        detected = {m for m, s in fmt_seen.items() if s == {"dotbracket"}}
        if detected != (declared & set(fmt_seen)):
            print(f"  NOTE format detection differs from the notebook's list: "
                  f"detected-only {sorted(detected - declared)}, "
                  f"declared-only {sorted((declared & set(fmt_seen)) - detected)}")
        else:
            print(f"  format detection agrees with the notebook's declared list "
                  f"({len(detected)} dot-bracket methods)")
        if unparsed:
            print(f"  unparseable dot-bracket cells (excluded, not scored 0): {unparsed}")

        ps = pd.DataFrame(per_seq)
        ps.to_csv(OUT / f"per_sequence_{key}.tsv", sep="\t", index=False)

        b1f = b1f_scores(cfg["b1f_from"]) if cfg["b1f_from"] else {}
        if b1f:
            common = sorted(set(b1f) & set(ps.rna_id))
            add = pd.DataFrame([{"rna_id": i, "method": "B1f", "f1": b1f[i],
                                 "family": i.split("_")[0]} for i in common])
            ps = pd.concat([ps, add], ignore_index=True)
            print(f"  B1f available for {len(common)} of {ps.rna_id.nunique()} RNAs")
        else:
            print("  B1f not yet computed for this setting")

        agg = ps.groupby("method").f1.agg(["count", "mean", "median"]).sort_values(
            "mean", ascending=False)
        for method, r in agg.iterrows():
            mark = "  <-- baseline" if method == "B1f" else ""
            print(f"    {method:>20} n={int(r['count']):6d} mean={r['mean']:.6f} "
                  f"median={r['median']:.6f}{mark}")
            rows.append({"setting": key, "method": method, "n": int(r["count"]),
                         "mean_f1": round(r["mean"], 9),
                         "median_f1": round(r["median"], 9),
                         "note": cfg["note"]})

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "sincfold_nonts0_summary.tsv", sep="\t", index=False)
    print(f"\nwrote {OUT / 'sincfold_nonts0_summary.tsv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
