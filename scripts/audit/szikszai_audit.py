#!/usr/bin/env python
"""Szikszai et al. 2022, both protocols, with the baseline inserted.

Round 5 §4.  This paper argues that deep learning models for RNA secondary
structure report impressive intra-family numbers and fail across families,
and it demonstrates the gap on ArchiveII with its own CNN.  The splits it
used are the ones this audit already holds: ``ct/k-fold`` and
``ct/fam-fold`` from ``ct-splits.tar.gz``, whose per-family test counts
(1283, 918, 557, 462, 454, 74, 67, 35, 15) reproduce its Table 3 exactly.

The published values below are transcribed from the full text fetched to
``$RBA5_DATA_ROOT/literature/fulltext/PMC9364374.xml`` (Table 3, "Performance
of the demonstrative model separated by RNA family").  The paper's baseline
column is RNAstructure 6.3 free energy minimisation, not RNAfold, so it does
not anchor this audit's scoring rule the way a shared program would: the two
are compared but the condition is certified only as far as that allows, and
the row is Tier D for it.

What the insertion shows is not a correction.  It is agreement, pushed
further than the paper pushed it: across families the copy baseline is
useless, exactly as the paper's thesis requires, while within families it
does not merely inflate the model's number, it exceeds it.

Usage::

    python scripts/audit/szikszai_audit.py --jobs 16
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from rba5 import rinalmo, scoring, stats  # noqa: E402
from rba5.nn_baseline import build_templates  # noqa: E402
from rba5.nnsearch import mask_query, search_one  # noqa: E402
from rba5.transfer import transfer_pairs  # noqa: E402

KFOLD = rinalmo.DATA / "ct" / "k-fold"
OUT = ROOT / "results" / "tables" / "szikszai"
PRED = ROOT / "results" / "predictions" / "szikszai"

#: Table 3, transcribed from the fetched full text.  ``baseline_f1`` is
#: RNAstructure 6.3 MFE; ``kfold_f1`` and ``famfold_f1`` are the paper's CNN
#: under its two cross-validation protocols.
PUBLISHED = {
    "5s":        dict(family="5S rRNA", n=1283, baseline_f1=0.63, kfold_f1=0.94, famfold_f1=0.46),
    "srp":       dict(family="SRP RNA", n=918, baseline_f1=0.64, kfold_f1=0.81, famfold_f1=0.50),
    "tRNA":      dict(family="tRNA", n=557, baseline_f1=0.80, kfold_f1=0.97, famfold_f1=0.65),
    "tmRNA":     dict(family="tmRNA", n=462, baseline_f1=0.43, kfold_f1=0.64, famfold_f1=0.41),
    "RNaseP":    dict(family="RNase P RNA", n=454, baseline_f1=0.55, kfold_f1=0.66, famfold_f1=0.48),
    "grp1":      dict(family="Group I Intron", n=74, baseline_f1=0.53, kfold_f1=0.53, famfold_f1=0.49),
    "16s":       dict(family="16S rRNA", n=67, baseline_f1=0.58, kfold_f1=0.60, famfold_f1=0.48),
    "telomerase": dict(family="Telomerase RNA", n=35, baseline_f1=0.50, kfold_f1=0.61, famfold_f1=0.45),
    "23s":       dict(family="23S rRNA", n=15, baseline_f1=0.73, kfold_f1=0.68, famfold_f1=0.54),
}
PUBLISHED_MEAN = dict(baseline_f1=0.60, kfold_f1=0.72, famfold_f1=0.50)

_POOL: dict = {}


def family_of(stem: str) -> str:
    """The family a CT file's stem names, as the directory layout spells it."""
    head = stem.split("_")[0]
    return {"5s": "5s", "16s": "16s", "23s": "23s", "srp": "srp",
            "grp1": "grp1", "tRNA": "tRNA", "tmRNA": "tmRNA",
            "RNaseP": "RNaseP", "telomerase": "telomerase"}.get(head, head)


def load_kfold(fold: int, partition: str) -> dict[str, dict]:
    d = KFOLD / str(fold) / partition
    out = {}
    for p in sorted(d.glob("*.ct")):
        seq, pairs = rinalmo.read_ct(p)
        out[p.stem] = {"sequence": seq, "pairs": pairs,
                       "family": family_of(p.stem), "length": len(seq)}
    return out


def _init(train: dict) -> None:
    templates, objects, exact = build_templates(
        {k: v["sequence"] for k, v in train.items()},
        {k: v["pairs"] for k, v in train.items()})
    _POOL.update(templates=templates, objects=objects, exact=exact, train=train)


def _work(item):
    rid, rec = item
    seq, ref, L = rec["sequence"], set(rec["pairs"]), rec["length"]
    hits = search_one(mask_query(seq), _POOL["templates"], top_k=1,
                      query_masked=True)
    rows = []
    for method, filtered in (("B1", False), ("B1f", True)):
        if not hits:
            rows.append({"rna_id": rid, "method": method, "abstained": 1,
                         "family": rec["family"]})
            continue
        h = hits[0]
        pred, _ = transfer_pairs(seq, _POOL["objects"][h.template_id],
                                 complementarity_filter=filtered)
        f1 = scoring.score(set(pred), ref)["f1"]
        rows.append({"rna_id": rid, "method": method, "abstained": 0,
                     "f1": f1, "family": rec["family"],
                     "nn_identity": h.identity, "nn_template": h.template_id})
    tid = _POOL["exact"].get(seq)
    if tid is None:
        rows.append({"rna_id": rid, "method": "B_exact", "abstained": 1,
                     "family": rec["family"]})
    else:
        f1 = scoring.score(set(_POOL["train"][tid]["pairs"]), ref)["f1"]
        rows.append({"rna_id": rid, "method": "B_exact", "abstained": 0,
                     "f1": f1, "family": rec["family"], "nn_identity": 1.0,
                     "nn_template": tid})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=16)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    PRED.mkdir(parents=True, exist_ok=True)

    frames = []
    for fold in range(5):
        # Early stopping selects on the valid partition, so the supervised
        # training set is train alone -- the same distinction A-21 turned on
        # for sincFold, applied here before it can bite.
        train, test = load_kfold(fold, "train"), load_kfold(fold, "test")
        if not test:
            continue
        rows = []
        with mp.Pool(args.jobs, initializer=_init, initargs=(train,)) as pool:
            for out in pool.imap_unordered(_work, sorted(test.items()),
                                           chunksize=4):
                rows.extend(out)
        d = pd.DataFrame(rows)
        d["fold"] = fold
        d.to_csv(PRED / f"kfold_{fold}.tsv.gz", sep="\t", index=False)
        frames.append(d)
        b = d[(d.method == "B1f") & (d.abstained == 0)]
        print(f"  fold {fold}: {len(test)} test, B1f {b.f1.mean():.6f}",
              flush=True)

    kf = pd.concat(frames, ignore_index=True)

    # The family-fold side was computed by rinalmo_baselines.py on the same
    # archive's fam-fold directories; read it rather than recompute it.
    ff_rows = []
    for fam in rinalmo.FAMILIES:
        p = ROOT / "results" / "predictions" / "rinalmo" / f"famfold_{fam}.tsv.gz"
        if p.exists():
            ff_rows.append(pd.read_csv(p, sep="\t"))
    ff = pd.concat(ff_rows, ignore_index=True) if ff_rows else pd.DataFrame()

    rows = []
    for fam, pub in PUBLISHED.items():
        k = kf[(kf.method == "B1f") & (kf.abstained == 0) & (kf.family == fam)]
        f = (ff[(ff.method == "B1f") & (ff.abstained == 0) & (ff.family == fam)]
             if not ff.empty else pd.DataFrame())
        rows.append({
            "family_dir": fam, "family": pub["family"],
            "n_published": pub["n"], "n_here": int(len(k)),
            "published_baseline_RNAstructure_f1": pub["baseline_f1"],
            "published_kfold_f1": pub["kfold_f1"],
            "published_famfold_f1": pub["famfold_f1"],
            "b1f_kfold_f1": round(float(k.f1.mean()), 6) if len(k) else "",
            "b1f_famfold_f1": (round(float(f.f1_strict_pairs.mean()), 6)
                               if len(f) else ""),
            "b1f_minus_model_kfold": (round(float(k.f1.mean()) - pub["kfold_f1"], 6)
                                      if len(k) else ""),
            "b1f_minus_model_famfold": (round(float(f.f1_strict_pairs.mean())
                                              - pub["famfold_f1"], 6)
                                        if len(f) else ""),
        })
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "szikszai_table3_audit.tsv", sep="\t", index=False)

    print("\n" + t[["family", "n_published", "n_here",
                    "published_kfold_f1", "b1f_kfold_f1",
                    "published_famfold_f1", "b1f_famfold_f1"]].to_string(index=False))

    kb = kf[(kf.method == "B1f") & (kf.abstained == 0)]
    fb = ff[(ff.method == "B1f") & (ff.abstained == 0)] if not ff.empty else None
    print(f"\npooled: B1f k-fold {kb.f1.mean():.6f} against published "
          f"{PUBLISHED_MEAN['kfold_f1']}")
    if fb is not None:
        print(f"        B1f family-fold {fb.f1_strict_pairs.mean():.6f} against "
              f"published {PUBLISHED_MEAN['famfold_f1']}")
    # Per-family is the paper's own unit of report, so the interval clusters
    # on it; with nine families it is wide and is not dressed up as more.
    if fb is not None:
        a = {r.family_dir: r.b1f_kfold_f1 for r in t.itertuples()
             if r.b1f_kfold_f1 != ""}
        b = {r.family_dir: r.published_kfold_f1 for r in t.itertuples()
             if r.b1f_kfold_f1 != ""}
        res = stats.paired_difference(a, b, {k: k for k in a}, seed=20270107)
        print(f"        per-family B1f minus model, k-fold: {res['diff']:+.4f} "
              f"[{res['ci_low']:+.4f}, {res['ci_high']:+.4f}] "
              f"over {res['n_cluster']} families, "
              f"{'supported' if res['excludes_zero'] else 'spans zero'}")
    print(f"wrote {(OUT / 'szikszai_table3_audit.tsv').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
