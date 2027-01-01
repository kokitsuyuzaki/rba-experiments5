#!/usr/bin/env python
"""Assemble the round-4 deliverable tables from the per-sequence results.

Everything here is derived; no number is entered by hand.  The inputs are the
per-sequence score files written by the audit scripts, and every output row
can be traced back to one of them through ``source`` columns.

Outputs
-------
``benchmark_registry.tsv``
    One row per evaluation setting: which paper, which test set, how many
    RNAs, which scoring rule, and -- the column that stops double counting --
    ``source_data``, the underlying collection, plus ``duplicate_of``, naming
    the setting it is the same test set as.
``master_audit.tsv``
    One row per (setting, method): the score, the rank, and the comparison
    against B1f with a family cluster bootstrap.
``rank_reversals.tsv``
    Only the comparisons where inserting B1f changes who leads, classified
    into a numeric flip and a statistically supported one.
``paper_level_summary.tsv``
    The nine win/loss tallies round 4 asks to be kept separate.
``non_TS0_audit.tsv``
    The same, with TS0-derived settings excluded.

Counting rules
--------------
* Papers, evaluation settings, distinct test sets and distinct source
  collections are counted **separately**, because several audited papers
  evaluate on the same test set and that is not replication.
* Raw F1 is never averaged across papers or across scoring rules.
* Tier D comparisons get no paired test: there are no per-sequence values to
  pair, so only a margin is reported.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from rba5.stats import paired_difference  # noqa: E402

TAB = ROOT / "results" / "tables"
PRED = ROOT / "results" / "predictions"

BASELINES = {"B1", "B1f", "B_exact", "B0", "B3"}
PRIMARY = "B1f"

#: Every audited evaluation setting.  ``source_data`` is what the test RNAs
#: were drawn from, so that two settings on the same collection are visible as
#: such; ``duplicate_of`` names an earlier setting with the identical id list.
REGISTRY = [
    # --- Zablocki et al. 2025, rna-llm-folding (Tier C) -------------------
    dict(setting="ArchiveII_kfold", paper="Zablocki2025", tier="C",
         benchmark="ArchiveII random 5-fold CV", source_data="ArchiveII",
         rule="f1_strict", n=3864, ts0_derived=False, duplicate_of="",
         per_sequence=True),
    dict(setting="ArchiveII_famfold", paper="Zablocki2025", tier="C",
         benchmark="ArchiveII leave-one-family-out CV", source_data="ArchiveII",
         rule="f1_strict", n=3864, ts0_derived=False, duplicate_of="",
         per_sequence=True),
    dict(setting="PDB-RNA", paper="Zablocki2025", tier="C",
         benchmark="PDB-RNA held-out test", source_data="PDB",
         rule="f1_strict", n=62, ts0_derived=False, duplicate_of="",
         per_sequence=True),
    dict(setting="bpRNA_TS0", paper="Zablocki2025", tier="C",
         benchmark="bpRNA TS0", source_data="bpRNA",
         rule="f1_strict", n=1305, ts0_derived=True, duplicate_of="",
         per_sequence=True),
    dict(setting="bpRNA_new", paper="Zablocki2025", tier="C",
         benchmark="bpRNA-new", source_data="bpRNA-new",
         rule="f1_strict", n=5401, ts0_derived=False, duplicate_of="",
         per_sequence=True),
    # --- Bugnon et al. 2024, sincFold (Tier C) ----------------------------
    dict(setting="sincfold_ArchiveII_seqwise", paper="sincFold2024", tier="C",
         benchmark="ArchiveII sequence-wise CV", source_data="ArchiveII",
         rule="f1_strict", n=3864, ts0_derived=False,
         duplicate_of="ArchiveII_kfold", per_sequence=True),
    dict(setting="sincfold_ArchiveII_famwise", paper="sincFold2024", tier="C",
         benchmark="ArchiveII family-wise CV", source_data="ArchiveII",
         rule="f1_strict", n=3864, ts0_derived=False,
         duplicate_of="ArchiveII_famfold", per_sequence=True),
    dict(setting="sincfold_RNAstralign", paper="sincFold2024", tier="C",
         benchmark="RNAstralign 5-fold CV", source_data="RNAstralign",
         rule="f1_strict", n=22611, ts0_derived=False, duplicate_of="",
         per_sequence=True),
    # --- Zhu et al., BPfold (Tier C, promoted this round) -----------------
    dict(setting="bpfold_bpRNA", paper="BPfold", tier="C",
         benchmark="bpRNA TS0", source_data="bpRNA",
         rule="f1_strict", n=1305, ts0_derived=True, duplicate_of="",
         per_sequence=True),
    dict(setting="bpfold_archiveII", paper="BPfold", tier="C",
         benchmark="archiveII (3,966 build)", source_data="ArchiveII",
         rule="f1_strict", n=3966, ts0_derived=False, duplicate_of="",
         per_sequence=True),
    dict(setting="bpfold_bpRNAnew", paper="BPfold", tier="C",
         benchmark="bpRNA-new", source_data="bpRNA-new",
         rule="f1_strict", n=5401, ts0_derived=False, duplicate_of="",
         per_sequence=True),
    dict(setting="bpfold_Rfam12.3-14.10", paper="BPfold", tier="C",
         benchmark="Rfam 12.3-14.10 new families", source_data="Rfam",
         rule="f1_strict", n=10791, ts0_derived=False, duplicate_of="",
         per_sequence=True),
    dict(setting="bpfold_PDB_test", paper="BPfold", tier="C",
         benchmark="PDB test (TS1+TS2+TS3)", source_data="PDB",
         rule="f1_strict", n=116, ts0_derived=False, duplicate_of="",
         per_sequence=True),
]


def rfam_clusters() -> dict[str, str]:
    """``id -> Rfam family``, the resampling unit for the cluster bootstrap.

    The id prefix will not do as a cluster key outside ArchiveII.  Every
    bpRNA id begins ``bpRNA``, so using the prefix puts all 1,305 TS0 RNAs in
    one cluster, and a bootstrap over a single cluster has no variation at
    all: it returns an interval of zero width centred on the point estimate.
    That is how a degenerate interval can look like an extremely precise one.
    """
    out: dict[str, str] = {}
    for path in sorted((TAB / "rfam").glob("rfam_*.tsv")):
        df = pd.read_csv(path, sep="\t")
        for rid, fam in zip(df.rna_id, df.rfam_acc):
            if not pd.isna(fam):
                out[rid] = str(fam)
    return out


def cluster_key(rid: str, rfam: dict[str, str]) -> str:
    """Rfam family if annotated, else the id prefix, else the id itself.

    Falling back to the id means an unannotated RNA is its own cluster, which
    is the conservative choice: it never merges two RNAs whose relatedness we
    have not established, and ``docs/analysis_plan.md`` §7 forbids grouping
    unannotated RNAs together as if that were evidence of anything.
    """
    fam = rfam.get(rid)
    if fam:
        return fam
    prefix = rid.split("_")[0]
    return prefix if prefix and prefix != "bpRNA" else rid


def load_per_sequence() -> dict[str, pd.DataFrame]:
    """Per-sequence F1 for every setting, with baselines folded in."""
    out: dict[str, pd.DataFrame] = {}

    # rna-llm-folding settings: published methods plus our baselines.
    for s in ("ArchiveII_kfold", "ArchiveII_famfold", "PDB-RNA", "bpRNA_TS0", "bpRNA_new"):
        p = TAB / "rnallm" / f"per_sequence_{s}.tsv"
        if not p.exists():
            continue
        pub = pd.read_csv(p, sep="\t")[["id", "llm", "f1", "family"]]
        pub.columns = ["rna_id", "method", "f1", "family"]
        frames = [pub]
        for f in sorted((PRED / "rnallm").glob(f"{s}*.tsv.gz")):
            d = pd.read_csv(f, sep="\t")
            d = d[d.abstained == 0]
            frames.append(pd.DataFrame({"rna_id": d.rna_id, "method": d.method,
                                        "f1": d.f1, "family": d.nn_template_family}))
        out[s] = pd.concat(frames, ignore_index=True)

    # sincFold settings.
    for s in ("sincfold_ArchiveII_seqwise", "sincfold_ArchiveII_famwise",
              "sincfold_RNAstralign"):
        p = TAB / "sincfold" / f"per_sequence_{s}.tsv"
        if p.exists():
            d = pd.read_csv(p, sep="\t")
            b1f_src = {"sincfold_ArchiveII_seqwise": "ArchiveII_kfold",
                       "sincfold_ArchiveII_famwise": "ArchiveII_famfold",
                       "sincfold_RNAstralign": "RNAstralign_kfold"}[s]
            frames = [d[["rna_id", "method", "f1", "family"]]]
            for f in sorted((PRED / "rnallm").glob(f"{b1f_src}*.tsv.gz")):
                b = pd.read_csv(f, sep="\t")
                b = b[b.abstained == 0]
                frames.append(pd.DataFrame({"rna_id": b.rna_id, "method": b.method,
                                            "f1": b.f1, "family": b.nn_template_family}))
            out[s] = pd.concat(frames, ignore_index=True)

    # BPfold settings.
    bp = TAB / "bpfold" / "per_sequence_bpfold.tsv"
    if bp.exists():
        allbp = pd.read_csv(bp, sep="\t")
        for name, g in allbp.groupby("testset"):
            s = f"bpfold_{name}"
            frames = [pd.DataFrame({"rna_id": g.rna_id, "method": "BPfold",
                                    "f1": g.f1,
                                    "family": g.rna_id.str.split("_").str[0]})]
            f = PRED / "bpfold" / f"{name}.tsv.gz"
            if f.exists():
                b = pd.read_csv(f, sep="\t")
                b = b[b.abstained == 0]
                frames.append(pd.DataFrame({"rna_id": b.rna_id, "method": b.method,
                                            "f1": b.f1, "family": b.nn_template_family}))
            out[s] = pd.concat(frames, ignore_index=True)
    return out


def main() -> int:
    reg = pd.DataFrame(REGISTRY)
    per_seq = load_per_sequence()
    rfam = rfam_clusters()
    print(f"Rfam family known for {len(rfam)} ids\n")

    # ---- master audit --------------------------------------------------
    rows, flips = [], []
    for _, r in reg.iterrows():
        s = r.setting
        if s not in per_seq:
            print(f"  no per-sequence data yet for {s}")
            continue
        d = per_seq[s].dropna(subset=["f1"])
        agg = d.groupby("method").f1.agg(["count", "mean", "median"])
        agg = agg.sort_values("mean", ascending=False)

        # Rank among the published methods and B1f only.  The other baselines
        # are diagnostics, not entrants: B_exact in particular scores on just
        # the fraction of the test set it covers, so letting it take a rank
        # would push B1f down a place for a score computed on a different set
        # of RNAs.
        ranked = [m for m in agg.index if m not in (BASELINES - {PRIMARY})]
        rank_of = {m: i + 1 for i, m in enumerate(ranked)}
        agg["rank"] = [rank_of.get(m, "") for m in agg.index]

        b1f = d[d.method == PRIMARY].set_index("rna_id").f1.to_dict()
        fams = {i: cluster_key(i, rfam) for i in d.rna_id.unique()}
        published = [m for m in agg.index if m not in BASELINES]
        leader = published[0] if published else ""
        leader_score = agg.loc[leader, "mean"] if leader else float("nan")

        for method, a in agg.iterrows():
            row = {"setting": s, "paper": r.paper, "tier": r.tier,
                   "benchmark": r.benchmark, "source_data": r.source_data,
                   "rule": r.rule, "ts0_derived": r.ts0_derived,
                   "duplicate_of": r.duplicate_of,
                   "method": method, "is_baseline": method in BASELINES,
                   "n": int(a["count"]), "mean_f1": round(a["mean"], 9),
                   "median_f1": round(a["median"], 9),
                   "rank": a["rank"],
                   "published_leader": leader,
                   "published_leader_f1": round(leader_score, 9) if leader else ""}
            if method == PRIMARY and leader:
                other = d[d.method == leader].set_index("rna_id").f1.to_dict()
                common = sorted(set(b1f) & set(other))
                if common:
                    res = paired_difference(
                        {i: b1f[i] for i in common}, {i: other[i] for i in common},
                        clusters={i: fams.get(i, "unknown") for i in common},
                        n_boot=10000, seed=4,
                    )
                    row.update({
                        "b1f_minus_leader": round(res["diff"], 6),
                        "ci_low": round(res["ci_low"], 6),
                        "ci_high": round(res["ci_high"], 6),
                        "excludes_zero": res["excludes_zero"],
                        "n_cluster": res["n_cluster"],
                        "wins": res["wins"], "losses": res["losses"],
                        "ties": res["ties"],
                    })
                    verdict = ("supported_flip" if res["diff"] > 0 and res["excludes_zero"]
                               else "numeric_flip" if res["diff"] > 0
                               else "lead_retained_supported" if res["excludes_zero"]
                               else "lead_retained_unsupported")
                    row["verdict"] = verdict
                    flips.append({
                        "setting": s, "paper": r.paper, "benchmark": r.benchmark,
                        "source_data": r.source_data, "ts0_derived": r.ts0_derived,
                        "duplicate_of": r.duplicate_of,
                        "published_leader": leader,
                        "published_leader_f1": round(leader_score, 9),
                        "b1f_f1": round(a["mean"], 9),
                        "b1f_minus_leader": round(res["diff"], 6),
                        "ci_low": round(res["ci_low"], 6),
                        "ci_high": round(res["ci_high"], 6),
                        "n_cluster": res["n_cluster"], "verdict": verdict,
                    })
            rows.append(row)

    master = pd.DataFrame(rows)
    master.to_csv(TAB / "master_audit.tsv", sep="\t", index=False)
    rev = pd.DataFrame(flips)
    rev.to_csv(TAB / "rank_reversals.tsv", sep="\t", index=False)

    # ---- registry, with what is actually distinct -----------------------
    reg["audited"] = reg.setting.isin(per_seq)
    reg.to_csv(TAB / "benchmark_registry.tsv", sep="\t", index=False)

    # ---- the nine tallies, kept apart ----------------------------------
    def tally(sub: pd.DataFrame, rv: pd.DataFrame) -> dict:
        b = sub[sub.method == PRIMARY]
        return {
            "n_papers_audited": sub.paper.nunique(),
            "n_settings": sub.setting.nunique(),
            "n_distinct_testsets": sub[sub.duplicate_of == ""].setting.nunique(),
            "n_distinct_source_collections": sub.source_data.nunique(),
            "1_beat_the_proposed_method": int((rv.b1f_minus_leader > 0).sum()),
            "2_beat_the_best_published_score": int((b["rank"] == 1).sum()),
            "n_settings_with_b1f": int(len(b)),
            "3_reversed_the_published_leader": int((rv.verdict.isin(
                ["numeric_flip", "supported_flip"])).sum()),
            "4_statistically_supported_reversal": int((rv.verdict == "supported_flip").sum()),
            # Counted per paper, like every other tally in this row.  These
            # two read `.any()` and `.all()` over the pooled settings, which
            # returned a 0/1 flag sitting in a column of counts: with flips
            # in all three papers it printed 1.
            "5_won_on_at_least_one_setting": int(
                rv.groupby("paper").b1f_minus_leader.apply(lambda x: (x > 0).any()).sum()),
            "6_won_on_every_setting": int(
                rv.groupby("paper").b1f_minus_leader.apply(lambda x: (x > 0).all()).sum()),
            "7_won_outside_TS0": int((rv[~rv.ts0_derived].b1f_minus_leader > 0).sum()),
            "8_won_on_unseen_family_settings": int((rv[rv.setting.str.contains(
                "famfold|famwise")].b1f_minus_leader > 0).sum()),
            "9_won_on_PDB_derived_structures": int((rv[rv.source_data == "PDB"]
                                                    .b1f_minus_leader > 0).sum()),
        }

    summary = []
    summary.append({"scope": "all settings", **tally(master, rev)})
    summary.append({"scope": "TS0 excluded",
                    **tally(master[~master.ts0_derived], rev[~rev.ts0_derived])})
    summary.append({"scope": "ArchiveII excluded",
                    **tally(master[master.source_data != "ArchiveII"],
                            rev[rev.source_data != "ArchiveII"])})
    summary.append({"scope": "all bpRNA-derived excluded",
                    **tally(master[~master.source_data.isin(["bpRNA", "bpRNA-new"])],
                            rev[~rev.source_data.isin(["bpRNA", "bpRNA-new"])])})
    summary.append({"scope": "duplicate test sets excluded",
                    **tally(master[master.duplicate_of == ""],
                            rev[rev.duplicate_of == ""])})
    psum = pd.DataFrame(summary)
    psum.to_csv(TAB / "paper_level_summary.tsv", sep="\t", index=False)

    nonts0 = master[~master.ts0_derived]
    nonts0.to_csv(TAB / "non_TS0_audit.tsv", sep="\t", index=False)

    print("\n=== registry ===")
    print(reg[["setting", "paper", "tier", "n", "source_data", "ts0_derived",
               "duplicate_of", "audited"]].to_string(index=False))
    print("\n=== rank reversals ===")
    if not rev.empty:
        print(rev[["setting", "published_leader", "published_leader_f1", "b1f_f1",
                   "b1f_minus_leader", "ci_low", "ci_high", "verdict"]].to_string(index=False))
    print("\n=== tallies ===")
    print(psum.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
