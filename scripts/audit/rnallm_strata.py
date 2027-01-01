#!/usr/bin/env python
"""Stratified re-evaluation of fixed predictions, and the paired split contrast.

Three analyses, all on predictions that were made once and are never remade:

``strata`` (round 4 §3-2)
    Every published method and every baseline is rescored on nested subsets
    of the test set, defined by each test RNA's strongest tie to its own
    training set:

    ==  ================================================================
    A   all test RNAs
    B   drop those with a byte-identical training sequence
    C   drop those with maximum identity >= 0.90
    D   drop those with maximum identity >= 0.80
    E   drop those with maximum identity >= 0.70
    F   drop those with a same-Rfam-family training RNA
    G   drop those with a same-Rfam-clan training RNA
    ==  ================================================================

    **This is stratification of fixed predictions, not leakage removal by
    retraining.**  The two answer different questions and the distinction is
    kept everywhere in the output: a model that was trained with relatives in
    its training set keeps whatever it learned from them even when the
    relatives are dropped from the *test* set.  What the strata measure is
    how much of a published score is earned on test RNAs that had a close
    relative to lean on -- not what the model would have scored had it never
    seen one.  Only the retraining arms (§3-4, and Phase 8) estimate that.

``paired`` (round 4 §3-3)
    ArchiveII's random 5-fold CV and its leave-one-family-out CV test the
    *same* 3,864 RNAs, so each method's two scores pair RNA by RNA.  The
    drop from one to the other is reported per method with a family cluster
    bootstrap, and the baselines' drop is compared with the deep models'.

    The two settings differ in training-set size as well as in family
    overlap, so the difference is **not** the causal effect of family
    sharing alone.  It is reported as what it is: the cost of moving one
    fixed test set from a split that shares families to one that does not.

``exact`` (round 4 §3-1)
    Coverage and accuracy of the dictionary baseline B_exact.

Usage::

    python scripts/audit/rnallm_strata.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from rba5 import rnallm  # noqa: E402
from rba5.stats import paired_difference  # noqa: E402

PRED = ROOT / "results" / "predictions" / "rnallm"
TAB = ROOT / "results" / "tables"
OUT = TAB / "rnallm"

STRATA = [
    ("A", "all test RNAs", None),
    ("B", "no identical training sequence", "exact"),
    ("C", "max identity < 0.90", 0.90),
    ("D", "max identity < 0.80", 0.80),
    ("E", "max identity < 0.70", 0.70),
    ("F", "no same-Rfam-family training RNA", "family"),
    ("G", "no same-Rfam-clan training RNA", "clan"),
]


def rfam_map() -> dict[str, tuple[str, str]]:
    out: dict[str, tuple[str, str]] = {}
    for path in sorted((TAB / "rfam").glob("rfam_*.tsv")):
        df = pd.read_csv(path, sep="\t")
        for rid, fam, clan in zip(df.rna_id, df.rfam_acc, df.get("clan_acc", "")):
            out[rid] = ("" if pd.isna(fam) else str(fam), "" if pd.isna(clan) else str(clan))
    return out


def annotate(setting: str, rfam) -> pd.DataFrame:
    """Per test RNA: its ties to its own training set."""
    cfg = rnallm.SETTINGS[setting]
    ref = rnallm.load_sequences(cfg["dataset"], rnallm.setting_repo(setting))
    rows = []
    for fold in cfg["folds"]:
        test_ids, train_ids = rnallm.split_ids(setting, fold)
        train = ref.loc[train_ids]
        train_seq = set(train.sequence)
        train_fams = {rfam.get(i, ("", ""))[0] for i in train_ids} - {""}
        train_clans = {rfam.get(i, ("", ""))[1] for i in train_ids} - {""}
        tag = setting + ("" if fold is None else f"_{fold}")
        nn_path = PRED / f"{tag}.tsv.gz"
        nn = {}
        if nn_path.exists():
            d = pd.read_csv(nn_path, sep="\t")
            d = d[d.method == "B1f"]
            nn = dict(zip(d.rna_id, d.nn_identity))
        for rid in test_ids:
            fam, clan = rfam.get(rid, ("", ""))
            rows.append({
                "rna_id": rid,
                "fold": "" if fold is None else fold,
                "family": rid.split("_")[0],
                "rfam_family": fam,
                "rfam_clan": clan,
                "exact_seq": ref.sequence.loc[rid] in train_seq,
                "max_identity": nn.get(rid, float("nan")),
                "same_family": bool(fam) and fam in train_fams,
                "same_clan": bool(clan) and clan in train_clans,
            })
    return pd.DataFrame(rows).set_index("rna_id")


def keep_mask(ann: pd.DataFrame, kind) -> pd.Series:
    if kind is None:
        return pd.Series(True, index=ann.index)
    if kind == "exact":
        return ~ann.exact_seq
    if kind == "family":
        return ~ann.same_family
    if kind == "clan":
        return ~ann.same_clan
    return ~(ann.max_identity >= kind)


def method_scores(setting: str) -> pd.DataFrame:
    """Per-sequence F1 for every published method and every baseline.

    The published frame is optional.  RNAstralign's published methods are
    rescored from sincFold's repository rather than from this one, so the
    file is absent here; the baselines alone are still enough for the
    dictionary-coverage part, which asks only what a verbatim lookup
    answers and is not a comparison with anybody.
    """
    frames = []
    pub_path = OUT / f"per_sequence_{setting}.tsv"
    if pub_path.exists():
        pub = pd.read_csv(pub_path, sep="\t")
        pub = pub[["id", "llm", "f1"]].rename(
            columns={"id": "rna_id", "llm": "method"})
        frames.append(pub)
    for fold in rnallm.SETTINGS[setting]["folds"]:
        tag = setting + ("" if fold is None else f"_{fold}")
        p = PRED / f"{tag}.tsv.gz"
        if p.exists():
            d = pd.read_csv(p, sep="\t")
            frames.append(d[["rna_id", "method", "f1", "abstained"]])
    out = pd.concat(frames, ignore_index=True)
    # The published methods' frame carries no ``abstained`` column, so the
    # concatenation leaves NaN there.  Filling with 0 matters: a NaN compares
    # false against ``== 0`` and would silently drop every published method
    # from every stratum, leaving a table of baselines against each other.
    if "abstained" not in out.columns:
        out["abstained"] = 0
    out["abstained"] = out["abstained"].fillna(0).astype(int)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", nargs="*", default=list(rnallm.SETTINGS))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rfam = rfam_map()

    strata_rows, exact_rows = [], []
    per_setting_scores = {}

    for setting in args.settings:
        has_published = (OUT / f"per_sequence_{setting}.tsv").exists()
        ann = annotate(setting, rfam)
        sc = method_scores(setting)
        if sc.empty:
            print(f"skip {setting}: no predictions of any kind yet")
            continue
        if has_published:
            per_setting_scores[setting] = (ann, sc)
        else:
            print(f"  (published methods for {setting} are rescored from "
                  "sincFold's repository, so only the lookup baseline is "
                  "reported here)")
        print(f"\n=== {setting} ===")

        # ---- B_exact coverage (§3-1) ------------------------------------
        bx = sc[sc.method == "B_exact"]
        if len(bx):
            n = len(bx)
            cov = int((bx.abstained == 0).sum())
            scored = bx[bx.abstained == 0]
            exact_rows.append({
                "setting": setting, "n_test": n, "n_covered": cov,
                "coverage": round(cov / n, 6),
                "mean_f1_on_covered": round(scored.f1.mean(), 9) if cov else "",
                "median_f1_on_covered": round(scored.f1.median(), 9) if cov else "",
                "perfect_on_covered": int((scored.f1 == 1.0).sum()) if cov else 0,
            })
            print(f"  B_exact coverage {cov}/{n} = {cov/n:.4f}"
                  + (f", mean F1 on covered {scored.f1.mean():.6f}" if cov else ""))

        # ---- strata (§3-2) ----------------------------------------------
        baseline_name = "B1f"
        for code, desc, kind in STRATA:
            keep = keep_mask(ann, kind)
            ids = set(ann.index[keep])
            if not ids:
                continue
            sub = sc[sc.rna_id.isin(ids) & (sc.abstained == 0)]
            fams = ann.loc[sorted(ids)].rfam_family.replace("", "unknown")
            b1f = sub[sub.method == baseline_name].set_index("rna_id").f1.to_dict()
            for method, g in sub.groupby("method"):
                d = g.set_index("rna_id").f1.to_dict()
                row = {
                    "setting": setting, "stratum": code, "stratum_desc": desc,
                    "method": method, "n": len(d),
                    "n_family": fams.loc[sorted(set(d) & set(fams.index))].nunique(),
                    "mean_f1": round(sum(d.values()) / len(d), 9),
                    "median_f1": round(pd.Series(list(d.values())).median(), 9),
                }
                if method != baseline_name and b1f:
                    common = sorted(set(d) & set(b1f))
                    if common:
                        clusters = {i: fams.get(i, "unknown") for i in common}
                        res = paired_difference(
                            {i: b1f[i] for i in common}, {i: d[i] for i in common},
                            clusters=clusters, n_boot=2000, seed=11,
                        )
                        row["b1f_minus_method"] = round(res["diff"], 6)
                        row["ci_low"] = round(res["ci_low"], 6)
                        row["ci_high"] = round(res["ci_high"], 6)
                        row["excludes_zero"] = res["excludes_zero"]
                        row["wins"] = res["wins"]
                        row["losses"] = res["losses"]
                        row["ties"] = res["ties"]
                strata_rows.append(row)
            a = sub[sub.method == baseline_name]
            print(f"  {code} {desc:36s} n={keep.sum():5d}  B1f={a.f1.mean():.6f}")

    sdf = pd.DataFrame(strata_rows)
    sdf.to_csv(TAB / "strata_audit.tsv", sep="\t", index=False)
    pd.DataFrame(exact_rows).to_csv(TAB / "exact_dictionary_baseline.tsv", sep="\t", index=False)

    # ---- paired random-CV vs family-CV on the same 3,864 RNAs (§3-3) ----
    if "ArchiveII_kfold" in per_setting_scores and "ArchiveII_famfold" in per_setting_scores:
        ann_k, sc_k = per_setting_scores["ArchiveII_kfold"]
        ann_f, sc_f = per_setting_scores["ArchiveII_famfold"]
        shared = sorted(set(ann_k.index) & set(ann_f.index))
        print(f"\n=== paired random vs family split: {len(shared)} shared RNAs ===")
        prows = []
        for method in sorted(set(sc_k.method) & set(sc_f.method)):
            a = sc_k[(sc_k.method == method) & (sc_k.abstained == 0)].set_index("rna_id").f1
            b = sc_f[(sc_f.method == method) & (sc_f.abstained == 0)].set_index("rna_id").f1
            common = sorted(set(a.index) & set(b.index) & set(shared))
            if len(common) < 10:
                continue
            clusters = {i: ann_k.loc[i, "family"] for i in common}
            res = paired_difference(
                {i: a[i] for i in common}, {i: b[i] for i in common},
                clusters=clusters, n_boot=10000, seed=7,
            )
            prows.append({
                "method": method, "n": len(common), "n_family": res["n_cluster"],
                "random_cv_f1": round(a.loc[common].mean(), 9),
                "family_cv_f1": round(b.loc[common].mean(), 9),
                "drop": round(res["diff"], 6),
                "ci_low": round(res["ci_low"], 6), "ci_high": round(res["ci_high"], 6),
                "excludes_zero": res["excludes_zero"],
                "wins": res["wins"], "losses": res["losses"], "ties": res["ties"],
            })
            print(f"  {method:>12}  random {a.loc[common].mean():.4f} -> "
                  f"family {b.loc[common].mean():.4f}  drop {res['diff']:+.4f} "
                  f"[{res['ci_low']:+.4f}, {res['ci_high']:+.4f}]")
        pdf = pd.DataFrame(prows).sort_values("drop", ascending=False)
        pdf.to_csv(TAB / "split_change_paired.tsv", sep="\t", index=False)

        # Per family as well, since the drop is very uneven across families.
        frows = []
        for method in sorted(set(sc_k.method) & set(sc_f.method)):
            a = sc_k[(sc_k.method == method) & (sc_k.abstained == 0)].set_index("rna_id").f1
            b = sc_f[(sc_f.method == method) & (sc_f.abstained == 0)].set_index("rna_id").f1
            for fam in sorted(ann_k.family.unique()):
                ids = [i for i in ann_k.index[ann_k.family == fam] if i in a.index and i in b.index]
                if not ids:
                    continue
                frows.append({
                    "method": method, "family": fam, "n": len(ids),
                    "random_cv_f1": round(a.loc[ids].mean(), 9),
                    "family_cv_f1": round(b.loc[ids].mean(), 9),
                    "drop": round(a.loc[ids].mean() - b.loc[ids].mean(), 6),
                })
        pd.DataFrame(frows).to_csv(TAB / "split_change_by_family.tsv", sep="\t", index=False)

    print(f"\nwrote {TAB / 'strata_audit.tsv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
