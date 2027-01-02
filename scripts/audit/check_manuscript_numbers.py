#!/usr/bin/env python3
"""Check that the numbers in the manuscripts are the numbers in the results.

Every figure quoted in the text is supposed to be traceable to a machine-
readable result file.  This checks the claim mechanically for the numbers that
carry the paper's arguments, so a stale value cannot survive an edit, and it
checks the two manuscripts against each other so the English and Japanese
versions cannot drift apart.

A check names where the number lives and how to recompute it.  Three outcomes:
the number is in both manuscripts; it is in one and not the other, which is how
an edit applied to one file and skipped on the other shows up; or it is in
neither, which means the text and the results have diverged or the check has
gone stale.  Only the first passes.

Usage:
    python scripts/audit/check_manuscript_numbers.py
"""
from __future__ import annotations

import csv
import pathlib
import statistics
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]


def tsv(path: str) -> list[dict]:
    return list(csv.DictReader((ROOT / path).open(), delimiter="\t"))


def checks() -> list[tuple[str, str, list[str]]]:
    """(description, string that must appear, files it came from)."""
    out: list[tuple[str, str, list[str]]] = []

    # --- sincFold Tier C -------------------------------------------------
    t = {r["method"]: r for r in tsv("results/tables/sincfold/table_with_baseline.tsv")}
    out.append(("sincFold's published value, reproduced",
                f"{float(t['sincFold']['mean_f1']):.9f}",
                ["results/tables/sincfold/table_with_baseline.tsv"]))
    out.append(("their RNAfold and ours agreeing",
                f"{float(t['RNAfold']['mean_f1']):.9f}",
                ["results/tables/sincfold/table_with_baseline.tsv"]))
    out.append(("the transfer baseline under their scorer",
                f"{float(t['ours:B1f_transfer_filtered']['mean_f1']):.3f}",
                ["results/tables/sincfold/table_with_baseline.tsv"]))
    v = tsv("results/tables/sincfold/verdict.tsv")[0]
    out.append(("the margin over the table's leader",
                f"{abs(float(v['baseline_minus_leader'])):.3f}",
                ["results/tables/sincfold/verdict.tsv"]))
    out.append(("the family clusters that interval rests on",
                str(v["n_family_clusters"]),
                ["results/tables/sincfold/verdict.tsv"]))

    # --- Szikszai et al. 2022, both protocols -----------------------------
    # The section's whole claim is that these four numbers come from one
    # dataset and one baseline, so each is pinned to the audit table rather
    # than typed into the prose.
    sz = tsv("results/tables/szikszai/szikszai_table3_audit.tsv")
    src = ["results/tables/szikszai/szikszai_table3_audit.tsv"]
    for label, col in [
        ("the baseline under their sequence-wise split", "b1f_kfold_f1"),
        ("their own value on that split", "published_kfold_f1"),
        ("the baseline once whole families are held out", "b1f_famfold_f1"),
        ("their own value on that split", "published_famfold_f1"),
    ]:
        mean = sum(float(r[col]) for r in sz) / len(sz)
        out.append((label, f"{mean:.3f}", src))

    # --- annotation provenance -------------------------------------------
    pr = {r["source_db"]: r for r in tsv("results/plot_data/figure6_annotation_provenance.tsv")}
    out.append(("the share of Rfam reference pairs the projection reproduces",
                f"{float(pr['RFAM']['share_of_pairs_reproduced']) * 100:.1f}%",
                ["results/plot_data/figure6_annotation_provenance.tsv"]))
    # Checked as two numbers rather than one English phrase: the Japanese
    # writes the same fact in the other order, and a check that only matches
    # one language's word order reports drift where there is none.
    out.append(("the Rfam RNAs explained to 99% or better",
                f"{int(pr['RFAM']['n_at_99pct']):,}",
                ["results/plot_data/figure6_annotation_provenance.tsv"]))
    out.append(("the Rfam RNAs that is out of",
                f"{int(pr['RFAM']['n_rnas']):,}",
                ["results/plot_data/figure6_annotation_provenance.tsv"]))
    for db in ("CRW", "tmRNA", "RNP", "SRP"):
        out.append((f"the {db} share, which must not read as Rfam's",
                    f"{float(pr[db]['share_of_pairs_reproduced']) * 100:.1f}%",
                    ["results/plot_data/figure6_annotation_provenance.tsv"]))

    # --- shared consensus pairs ------------------------------------------
    sc = tsv("results/tables/shared_consensus_pairs_TS0.tsv")
    n_correct = sum(int(r["n_correct"]) for r in sc)
    n_shared = sum(int(r["n_shared_consensus"]) for r in sc)
    out.append(("correctly transferred pairs",
                f"{n_correct:,}", ["results/tables/shared_consensus_pairs_TS0.tsv"]))
    out.append(("those tracing to one consensus column",
                f"{n_shared:,}", ["results/tables/shared_consensus_pairs_TS0.tsv"]))
    out.append(("their share",
                f"{n_shared / n_correct:.3f}",
                ["results/tables/shared_consensus_pairs_TS0.tsv"]))

    # --- removal experiment ----------------------------------------------
    for r in tsv("results/tables/removal_estimands.tsv"):
        if r["condition"] != "E4_id70" or not r["relative_removal_C2_minus_B"]:
            continue
        out.append(("the total drop at 70% identity",
                    f"{float(r['total_drop_A_minus_B']):.4f}",
                    ["results/tables/removal_estimands.tsv"]))
        out.append(("the data-size effect",
                    f"{float(r['data_size_effect_A_minus_C2']):.4f}",
                    ["results/tables/removal_estimands.tsv"]))
        out.append(("the relative-removal effect, which must be shown as unresolved",
                    f"{float(r['relative_removal_C2_minus_B']):.4f}",
                    ["results/tables/removal_estimands.tsv"]))
        out.append(("the control arm's spread it is compared against",
                    f"{float(r['sd_C2']):.4f}",
                    ["results/tables/removal_estimands.tsv"]))
        out.append(("and the gap between the two controls",
                    f"{float(r['controls_disagree']):.4f}",
                    ["results/tables/removal_estimands.tsv"]))
        out.append(("the uniform control's answer for the same quantity",
                    f"{float(r['sensitivity_C1_minus_B']):.4f}",
                    ["results/tables/removal_estimands.tsv"]))
        out.append(("the full training set, three seeds",
                    f"{float(r['f_A_full']):.4f}",
                    ["results/tables/removal_estimands.tsv"]))
    # The conditions whose contrast is not identified, and the one that
    # measures the noise floor: quoted in the text, so pinned here.
    rm = {r["condition"]: r for r in tsv("results/tables/removal_estimands.tsv")}
    for cond, desc in (("E6_family", "the family-level total drop, reported undivided"),
                       ("E3_id80", "the noise floor: six RNAs removed and the arms "
                                   "still differ by this")):
        if cond in rm and rm[cond]["total_drop_A_minus_B"]:
            out.append((desc, f"{abs(float(rm[cond]['total_drop_A_minus_B'])):.4f}",
                        ["results/tables/removal_estimands.tsv"]))
    if "E6_family" in rm and rm["E6_family"]["controls_disagree"]:
        out.append(("how far apart the two family-level controls land",
                    f"{float(rm['E6_family']['controls_disagree']):.3f}",
                    ["results/tables/removal_estimands.tsv"]))

    # --- unique pair contrasts -------------------------------------------
    for r in tsv("results/tables/unique_pairs_contrasts_bpRNAnew.tsv"):
        if r["kind"] == "paired_contrast" and r["a"] == "MXfold2" and r["b"] == "RNAfold":
            out.append(("the paired MXfold2-minus-RNAfold difference",
                        f"{abs(float(r['mean_diff_per_sequence'])):.3f}",
                        ["results/tables/unique_pairs_contrasts_bpRNAnew.tsv"]))

    # --- family vs retrieval ---------------------------------------------
    fam = tsv("results/plot_data/family_vs_identity_TS0.tsv")
    have = [r for r in fam if r["f_F1_family_only"]]
    f4 = statistics.fmean(float(r["f_F4_family_random_exact"]) for r in have)
    out.append(("the exact expected F1 of copying a random family member",
                f"{f4:.3f}", ["results/plot_data/family_vs_identity_TS0.tsv"]))
    out.append(("the number of within-family transfers it averages",
                "135,492", ["results/plot_data/family_within_candidates_TS0.tsv.gz"]))

    # --- figure 4, the nearest-selection benefit by candidate count -------
    for r in tsv("results/plot_data/figure4_within_family.tsv"):
        if r["band"] == "2-3":
            out.append(("the smallest nearest-selection benefit",
                        f"{float(r['benefit']):+.3f}",
                        ["results/plot_data/figure4_within_family.tsv"]))
        if r["band"] == "100+":
            out.append(("the largest nearest-selection benefit",
                        f"{float(r['benefit']):+.3f}",
                        ["results/plot_data/figure4_within_family.tsv"]))

    # --- Tier D, the tables that take the baseline -----------------------
    td = tsv("results/tables/tier_d_audit.tsv")
    for row in td:
        if row["paper"] == "TrioFold":
            out.append(("TrioFold's value, whose lead is retained",
                        f"{float(row['proposed_value']):.3f}",
                        ["results/tables/tier_d_audit.tsv"]))
        if row["paper"] == "BPfold" and row["test_set"] == "archiveII":
            out.append(("BPfold's ArchiveII value, retained by a hair",
                        f"{float(row['proposed_value']):.3f}",
                        ["results/tables/tier_d_audit.tsv"]))
    ours = {(r["test_set"], r["method"]): float(r["value"])
            for r in tsv("results/tables/tier_d_our_baselines.tsv")}
    out.append(("the baseline on the cross-family set, which must not be hidden",
                f"{ours[('bpRNA-new', 'B1f_transfer_filtered')]:.3f}",
                ["results/tables/tier_d_our_baselines.tsv"]))
    out.append(("the baseline on ArchiveII against the paper's own training set",
                f"{ours[('archiveII', 'B1f_transfer_filtered')]:.3f}",
                ["results/tables/tier_d_our_baselines.tsv"]))

    # --- provenance, identity-matched ------------------------------------
    for r in tsv("results/tables/provenance_identity_matched_TS0.tsv"):
        if r["subset"] != "all pairs" or r["diff"] == "too_few_pairs":
            continue
        if r["window"] == "no window":
            out.append(("the raw same-route advantage, before matching",
                        f"{float(r['diff']):+.3f}",
                        ["results/tables/provenance_identity_matched_TS0.tsv"]))
        if r["window"] == "0.01":
            out.append(("what survives the tightest identity window",
                        f"{float(r['diff']):+.3f}",
                        ["results/tables/provenance_identity_matched_TS0.tsv"]))

    # --- unique recovery by pair type ------------------------------------
    for r in tsv("results/tables/unique_pairs_by_type_bpRNAnew.tsv"):
        if r["variable"] == "helix_length" and r["method"] == "MXfold2":
            if r["class"] == "isolated":
                out.append(("what a model uniquely recovers for an isolated pair",
                            f"{float(r['unique_recovery']):.3f}",
                            ["results/tables/unique_pairs_by_type_bpRNAnew.tsv"]))
            if r["class"] == ">=7 pairs":
                out.append(("and inside a long helix",
                            f"{float(r['unique_recovery']):.3f}",
                            ["results/tables/unique_pairs_by_type_bpRNAnew.tsv"]))
    # --- round 4: the overlap audit --------------------------------------
    ov = {r["setting"]: r for r in tsv("results/tables/exact_overlap_by_setting.tsv")}
    k = ov["ArchiveII_kfold"]
    out.append(("ArchiveII test RNAs with an identical training sequence",
                f"{int(k['OV1']):,}", ["results/tables/exact_overlap_by_setting.tsv"]))
    out.append(("and those sharing the structure too",
                f"{int(k['OV2']):,}", ["results/tables/exact_overlap_by_setting.tsv"]))
    out.append(("the share that is",
                f"{float(k['OV1_share']) * 100:.1f}%",
                ["results/tables/exact_overlap_by_setting.tsv"]))
    out.append(("the share sharing the structure",
                f"{float(k['OV2_share']) * 100:.1f}%",
                ["results/tables/exact_overlap_by_setting.tsv"]))
    if "bpfold_PDB_test" in ov:
        p4 = ov["bpfold_PDB_test"]
        out.append(("BPfold PDB test RNAs found verbatim in its training set",
                    str(int(p4["OV1"])), ["results/tables/exact_overlap_by_setting.tsv"]))
        out.append(("the share that is, the largest anywhere here",
                    f"{float(p4['OV1_share']) * 100:.1f}%",
                    ["results/tables/exact_overlap_by_setting.tsv"]))

    # --- round 4: the dictionary baseline --------------------------------
    dic = {r["setting"]: r for r in tsv("results/tables/exact_dictionary_baseline.tsv")}
    d = dic["ArchiveII_kfold"]
    out.append(("what a verbatim lookup scores where it answers",
                f"{float(d['mean_f1_on_covered']):.3f}",
                ["results/tables/exact_dictionary_baseline.tsv"]))
    out.append(("its answers that are exactly right",
                str(int(d["perfect_on_covered"])),
                ["results/tables/exact_dictionary_baseline.tsv"]))
    if "bpfold_PDB_test" in dic:
        out.append(("what it scores on BPfold's PDB test set",
                    f"{float(dic['bpfold_PDB_test']['mean_f1_on_covered']):.3f}",
                    ["results/tables/exact_dictionary_baseline.tsv"]))

    # --- round 4: the paired split contrast ------------------------------
    sp = {r["method"]: r for r in tsv("results/tables/split_change_paired.tsv")}
    for method, desc in (("B1f", "the baseline's drop between the two splits"),
                         ("ERNIE-RNA", "ERNIE-RNA's drop, the smallest"),
                         ("RiNALMo", "RiNALMo's drop")):
        if method in sp:
            out.append((desc, f"{float(sp[method]['drop']):.3f}",
                        ["results/tables/split_change_paired.tsv"]))
    out.append(("what the baseline falls to under the family split",
                f"{float(sp['B1f']['family_cv_f1']):.3f}",
                ["results/tables/split_change_paired.tsv"]))

    # --- round 4: the master audit ---------------------------------------
    ma = [r for r in tsv("results/tables/master_audit.tsv") if r["method"] == "B1f"]
    by = {r["setting"]: r for r in ma}
    for setting, desc in (("ArchiveII_kfold", "the baseline on ArchiveII's random split"),
                          ("bpRNA_TS0", "the baseline on bpRNA TS0"),
                          ("PDB-RNA", "the baseline on PDB-RNA")):
        if setting in by:
            out.append((desc, f"{float(by[setting]['mean_f1']):.3f}",
                        ["results/tables/master_audit.tsv"]))

    # --- round 4: cross-benchmark overlap --------------------------------
    bo = tsv("results/tables/benchmark_overlap.tsv")
    for r in bo:
        if r["row_set"].startswith("bpRNA-new") and r["col_set"].startswith("Rfam"):
            out.append(("what bpRNA-new shares with Rfam 12.3-14.10",
                        f"{float(r['share_of_row_in_col']) * 100:.0f}%",
                        ["results/tables/benchmark_overlap.tsv"]))
    # --- round 4: what the random split leaves -----------------------------
    st = [r for r in tsv("results/tables/strata_audit.tsv")
          if r["setting"] == "ArchiveII_kfold" and r["stratum"] == "F"
          and r["method"] == "B1f"]
    if st:
        n_no_family = int(st[0]["n"])
        out.append(("ArchiveII test RNAs with a same-family training RNA",
                    f"{3864 - n_no_family:,}", ["results/tables/strata_audit.tsv"]))
    # --- round 4: the split contrast family by family ----------------------
    fam = tsv("results/tables/split_change_by_family.tsv")
    for method, desc in (("B1f", "the baseline's per-family fall"),
                         ("ERNIE-RNA", "ERNIE-RNA's per-family fall")):
        drops = [float(r["drop"]) for r in fam if r["method"] == method]
        if drops:
            out.append((desc + ", smallest", f"{min(drops):.3f}",
                        ["results/tables/split_change_by_family.tsv"]))
            out.append((desc + ", largest", f"{max(drops):.3f}",
                        ["results/tables/split_change_by_family.tsv"]))
    b1f_fam = [float(r["family_cv_f1"]) for r in fam if r["method"] == "B1f"]
    if b1f_fam:
        out.append(("the baseline's best family under the family split",
                    f"{max(b1f_fam):.3f}",
                    ["results/tables/split_change_by_family.tsv"]))
    # --- round 4: BPfold's own duplicated sets -----------------------------
    dic2 = {r["setting"]: r for r in tsv("results/tables/exact_dictionary_baseline.tsv")}
    for setting, desc in (
            ("bpfold_archiveII", "the lookup on BPfold's archiveII duplicates"),
            ("bpfold_Rfam12.3-14.10",
             "what it scores where the same sequence carries a different annotation")):
        if setting in dic2 and dic2[setting]["mean_f1_on_covered"]:
            out.append((desc, f"{float(dic2[setting]['mean_f1_on_covered']):.3f}",
                        ["results/tables/exact_dictionary_baseline.tsv"]))
    if "bpfold_archiveII" in dic2:
        out.append(("its exact answers there",
                    str(int(dic2["bpfold_archiveII"]["perfect_on_covered"])),
                    ["results/tables/exact_dictionary_baseline.tsv"]))
    # --- round 4: does retraining reproduce the published one-hot? ---------
    oh = [float(r["f1"]) for r in tsv("results/tables/rnallm/per_sequence_ArchiveII_kfold.tsv")
          if r["llm"] == "one-hot"]
    if oh:
        out.append(("the published one-hot, five-fold mean",
                    f"{sum(oh) / len(oh):.3f}",
                    ["results/tables/rnallm/per_sequence_ArchiveII_kfold.tsv"]))
    oh0 = [float(r["f1"]) for r in tsv("results/tables/rnallm/per_sequence_ArchiveII_kfold.tsv")
           if r["llm"] == "one-hot" and r.get("fold") == "0"]
    if oh0:
        out.append(("and on the fold the ablation retrains",
                    f"{sum(oh0) / len(oh0):.3f}",
                    ["results/tables/rnallm/per_sequence_ArchiveII_kfold.tsv"]))
    # --- round 4: the retraining arms and the estimands they separate ------
    # Read from the results files rather than from the arms' published values:
    # the point of the check is that an arm re-run at another seed moves the
    # manuscripts too.  All fifteen runs are in, so all five arms and all five
    # contrasts are pinned, each with both ends of its interval.
    # The arm means are the mean over the three training seeds, which is what
    # the text quotes; the contrasts come from the paired file, not from
    # differencing these, because that is not how they are estimated.
    seeded = [r for r in tsv("results/tables/ablation/archiveii_onehot_by_seed.tsv")]
    by_arm: dict[str, list[float]] = {}
    for r in seeded:
        by_arm.setdefault(r["arm"], []).append(float(r["mean_f1"]))
    for arm, desc in (("A", "the published fold retrained, three seeds"),
                      ("B", "retraining with the duplicate sequences removed"),
                      ("C", "the same count removed at random"),
                      ("D", "everything above 0.80 identity removed"),
                      ("E", "the length- and GC-matched control")):
        if len(by_arm.get(arm, [])) == 3:
            out.append((desc, f"{statistics.mean(by_arm[arm]):.3f}",
                        ["results/tables/ablation/archiveii_onehot_by_seed.tsv"]))
    ct = {r["contrast"]: r for r in
          tsv("results/tables/ablation/archiveii_onehot_contrasts.tsv")}
    for name, desc in (("A-B", "the total drop"),
                       ("A-C", "the data-size effect, spanning zero"),
                       ("C-B", "the duplicate-specific effect, random control"),
                       ("E-B", "the same against the matched control"),
                       ("A-D", "what the identity threshold costs")):
        if name in ct:
            r = ct[name]
            out.append((desc, f"{abs(float(r['difference'])):.3f}",
                        ["results/tables/ablation/archiveii_onehot_contrasts.tsv"]))
            out.append(("  its interval, low", f"{float(r['ci_low']):+.3f}",
                        ["results/tables/ablation/archiveii_onehot_contrasts.tsv"]))
            out.append(("  its interval, high", f"{float(r['ci_high']):+.3f}",
                        ["results/tables/ablation/archiveii_onehot_contrasts.tsv"]))
    if "A-B" in ct:
        out.append(("the families the retraining interval rests on",
                    str(ct["A-B"]["n_family_clusters"]),
                    ["results/tables/ablation/archiveii_onehot_contrasts.tsv"]))
        out.append(("and the test RNAs with no Rfam assignment",
                    str(ct["A-B"]["n_unknown_family"]),
                    ["results/tables/ablation/archiveii_onehot_contrasts.tsv"]))

    # --- round 4: RNAstralign, the most redundant setting ------------------
    ov3 = {r["setting"]: r for r in tsv("results/tables/exact_overlap_by_setting.tsv")}
    if "RNAstralign_kfold" in ov3:
        r = ov3["RNAstralign_kfold"]
        out.append(("RNAstralign test RNAs with an identical training sequence",
                    f"{int(r['OV1']):,}", ["results/tables/exact_overlap_by_setting.tsv"]))
        out.append(("the share that is, the largest of all",
                    f"{float(r['OV1_share']) * 100:.1f}%",
                    ["results/tables/exact_overlap_by_setting.tsv"]))
        out.append(("and those sharing the structure as well",
                    f"{int(r['OV2']):,}", ["results/tables/exact_overlap_by_setting.tsv"]))
        out.append(("those at 90% identity or above",
                    f"{int(r['OV4']):,}", ["results/tables/exact_overlap_by_setting.tsv"]))
        out.append(("which is this share of the benchmark",
                    f"{int(r['OV4']) / int(r['n_test']) * 100:.1f}%",
                    ["results/tables/exact_overlap_by_setting.tsv"]))
    dic3 = {r["setting"]: r for r in tsv("results/tables/exact_dictionary_baseline.tsv")}
    if "RNAstralign_kfold" in dic3:
        r = dic3["RNAstralign_kfold"]
        out.append(("what a lookup scores on RNAstralign where it answers",
                    f"{float(r['mean_f1_on_covered']):.3f}",
                    ["results/tables/exact_dictionary_baseline.tsv"]))
        out.append(("its answers there that are exactly right",
                    f"{int(r['perfect_on_covered']):,}",
                    ["results/tables/exact_dictionary_baseline.tsv"]))
    st2 = {(r["stratum"], r["method"]): r
           for r in tsv("results/tables/strata_audit.tsv")
           if r["setting"] == "RNAstralign_kfold"}
    for stratum, desc in (("B", "the baseline there once exact matches are dropped"),
                          ("C", "and below 90% identity")):
        if (stratum, "B1f") in st2:
            out.append((desc, f"{float(st2[(stratum, 'B1f')]['mean_f1']):.3f}",
                        ["results/tables/strata_audit.tsv"]))
    return out


def check_table_numbering() -> int:
    """Each table number must name exactly one table, in each language.

    The manuscripts number tables by hand, which works only as long as no
    table carries a real caption: Quarto numbers a captioned table itself,
    starting again from 1, and the result is two different tables both
    called "Table 1" in one document.  That has happened twice, once from
    an included table and once from an inline one, and neither showed up in
    a build log --- the document rendered cleanly and was simply wrong.

    Two checks, because one would not be enough.  Caption *definitions* are
    counted in the sources, where a caption is marked and a prose reference
    is not; counting in the rendered text instead would also count every
    sentence that happens to end "... in Table 3."  Quarto's own numbering
    is then looked for in the rendered PDF, where it is the only place it
    appears, and where it prints a colon rather than the hand form's period.
    """
    problems = 0
    for lang, word, pdf in (("English", "Table", "paper.pdf"),
                            ("Japanese", "表", "paper_ja.pdf")):
        src = ""
        for f in sorted((ROOT / "manuscript").glob("*.qmd")) + \
                 sorted((ROOT / "manuscript").glob("_table*.md")):
            if f.name == "supplementary.qmd":
                continue
            if lang == "English" and ("_ja" in f.name):
                continue
            if lang == "Japanese" and f.name in ("paper.qmd",) :
                continue
            if lang == "Japanese" and f.name.startswith("_table") and "_ja" not in f.name:
                continue
            if lang == "English" and f.name == "paper_ja.qmd":
                continue
            src += f.read_text() + "\n"
        # A caption starts its own block, so a blank line (or the start of
        # the file) must precede it.  Without that, the check also catches a
        # wrapped sentence beginning a line with "Table 1. One confidence
        # interval had been copied ..." --- prose about a table, not a
        # caption, and the first thing this flagged.
        caption = rf"(?:\A|\n\n)\*?\*?{word} ([0-9]+)\. "
        nums = re.findall(caption, src)
        dupes = sorted({n for n in nums if nums.count(n) > 1})
        if dupes:
            problems += 1
            print(f"  FAIL    {lang}: caption number(s) used twice: {', '.join(dupes)}")
        else:
            print(f"  ok      {lang}: {len(nums)} table captions, all distinct")

        path = ROOT / "manuscript" / pdf
        if not path.exists():
            print(f"  skip    {pdf} is not built")
            continue
        text = subprocess.run(["pdftotext", str(path), "-"],
                              capture_output=True, text=True).stdout
        auto = re.findall(r"^Table [0-9]+:.*", text, re.M)
        if auto:
            problems += 1
            print(f"  FAIL    {pdf}: Quarto numbered {len(auto)} table(s) itself, "
                  "alongside the hand numbering:")
            for a in auto[:3]:
                print(f"            {a[:72]}")
        else:
            print(f"  ok      {pdf}: no table numbered by Quarto")
    return problems


def main() -> int:
    texts = {}
    for name in ("paper.qmd", "paper_ja.qmd"):
        # The prose sets negative numbers with a typographic minus (U+2212),
        # which is right in the text and wrong for a string comparison against
        # a formatted float.  Normalising here rather than in each check keeps
        # the checks written the way the numbers are computed.
        texts[name] = (ROOT / "manuscript" / name).read_text().replace("\u2212", "-")

    bad = only_one = 0
    todo = checks()
    for desc, needle, sources in todo:
        where = [n for n, t in texts.items() if needle in t]
        if len(where) == len(texts):
            print(f"  ok      {needle:>14}  {desc}")
        elif where:
            # Drift between the two manuscripts is the failure this exists to
            # catch, so one language carrying a number the other does not is
            # reported, not passed.  An edit applied to one file and silently
            # skipped on the other looks exactly like this.
            only_one += 1
            missing = [n for n in texts if n not in where]
            print(f"  ONE ONLY{needle:>14}  {desc}")
            print(f"          in {', '.join(where)}; absent from "
                  f"{', '.join(missing)}")
        else:
            bad += 1
            print(f"  MISSING {needle:>14}  {desc}")
            print(f"          computed from {', '.join(sources)}")

    print("\n=== table numbering ===")
    numbering = check_table_numbering()

    ok = len(todo) - bad - only_one
    print(f"\n{ok}/{len(todo)} numbers in both manuscripts; "
          f"{only_one} in one only; {bad} in neither")
    if bad:
        print("A missing number means the text and the results have diverged, or "
              "this check has gone stale. Both need a human look.")
    if only_one:
        print("A number in one manuscript and not the other usually means an "
              "edit was applied to one file and skipped on the other.")
    return 1 if (bad or only_one or numbering) else 0


if __name__ == "__main__":
    sys.exit(main())
