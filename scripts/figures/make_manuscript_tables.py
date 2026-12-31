#!/usr/bin/env python3
"""Render the manuscript's tables from the result files.

The tables are generated rather than typed so that every cell traces to a file
under ``results/``; nothing in the manuscript is transcribed by hand.

Writes manuscript/_table1.md ... _table3.md.
"""
from __future__ import annotations

import pathlib

import pandas as pd

REPO = pathlib.Path(__file__).resolve().parents[2]
OUT = REPO / "manuscript"

BENCHMARKS = [
    ("ArchiveII, as released by UFold",
     "results/predictions/archiveII_from_RNAStrAlign.tsv.gz", "RNAStrAlign",
     "/data/rba5/raw/ufold_gdrive/archiveII_ufold_ids.txt"),
    ("ArchiveII, full",
     "results/predictions/archiveII_from_RNAStrAlign.tsv.gz", "RNAStrAlign", None),
    ("TS0 (bpRNA-1m)", "results/predictions/TS0_from_TR0.tsv.gz", "TR0", None),
    ("TestSetA", "results/predictions/TestSetA_from_TrainSetA.tsv.gz", "TrainSetA", None),
    ("TestSetB", "results/predictions/TestSetB_from_TrainSetA.tsv.gz", "TrainSetA", None),
    ("bpRNA-new", "results/predictions/bpRNAnew_from_TR0.tsv.gz", "TR0", None),
]
SHOW = [("B1f_transfer_filtered", "1-NN transfer"),
        ("B3_retrieval_or_fold", "retrieval or fold"),
        ("B0_RNAfold", "RNAfold"),
        ("B5a_random_template", "random template")]


def md_table(header: list[str], rows: list[list[str]], align: str | None = None) -> str:
    sep = align or ("|" + "|".join(["---"] * len(header)) + "|")
    out = ["| " + " | ".join(header) + " |", sep]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out) + "\n"


def table1() -> str:
    rows = []
    for label, path, train, subset in BENCHMARKS:
        d = pd.read_csv(REPO / path, sep="\t")
        if subset:
            ids = {l.strip() for l in open(subset) if l.strip()}
            d = d[d.rna_id.isin(ids)]
        n = d.rna_id.nunique()
        vals = d.groupby("method").f_mx.mean()
        rows.append([label, train, f"{n:,}"] +
                    [f"{vals[m]:.3f}" if m in vals else "--" for m, _l in SHOW])
    header = ["test set", "training set", "n"] + [l for _m, l in SHOW]
    align = "|:--|:--|--:|" + "--:|" * len(SHOW)
    return ("Table 1. What a copy of one training RNA achieves, scored with each "
            "benchmark's own code. 1-NN transfer is the pre-declared primary "
            "baseline; random template is a negative control. F here is each paper's "
            "own averaging rule, under which an empty prediction scores 0; "
            "Table 2's median transfer F uses exact-match F1 with undefined "
            "values dropped, so the two are not comparable cell for cell.\n\n"
            + md_table(header, rows, align)
            + "\n: {tbl-colwidths=\"[26,14,8,13,13,13,13]\"}\n")


def table2() -> str:
    d = pd.read_csv(REPO / "results/tables/benchmark_exposure.tsv", sep="\t")
    order = ["ArchiveII as released by UFold (393)", "ArchiveII, full (3966)",
             "TS0 from TR0", "TestSetA from TrainSetA", "TestSetB from TrainSetA",
             "bpRNA-new from TR0"]
    d = d.set_index("label").loc[[x for x in order if x in set(d.label)]].reset_index()
    rows = []
    for _, r in d.iterrows():
        rows.append([
            r.label, f"{int(r.n_test):,}",
            f"{int(r['L1_verbatim_in_training'])} "
            f"({int(r['L1_verbatim_in_training']) / int(r.n_test):.1%})",
            f"{int(r['L1s_same_sequence_and_structure'])} "
            f"({int(r['L1s_same_sequence_and_structure']) / int(r.n_test):.1%})",
            f"{r['L2_identity_median']:.3f}",
            f"{int(r['L2_at_least_0.95'])}",
            f"{r['L6_transfer_structure_f1_median']:.3f}",
        ])
    header = ["test set and training set", "n", "verbatim", "+ same structure",
              "median identity", "≥ 0.95", "median transfer F"]
    align = "|:--|--:|--:|--:|--:|--:|--:|"
    return ("Table 2. What each test set shares with the training set it is "
            "evaluated against. Sharing a sequence is a property of the benchmark, "
            "not a verdict on any method; only the third column, where the "
            "reference structure is present too, is direct label exposure. The last "
            "column is a median of exact-match F1 over sequences with at least "
            "one reference pair, which is not the averaging rule of Table 1.\n\n"
            + md_table(header, rows, align)
            + "\n: {tbl-colwidths=\"[30,8,13,14,12,8,15]\"}\n")


def table3() -> str:
    d = pd.concat([pd.read_csv(REPO / f"results/tables/claim_audit_{a}.tsv", sep="\t")
                   for a in ("A01_MXfold2", "A02_UFold")], ignore_index=True)
    d = d[d.baseline.isin(["B1f_transfer_filtered", "B3_retrieval_or_fold"])]
    name = {"A01-T2-seqwise": "MXfold2 T2 seq-wise, TS0",
            "A01-T2-famwise": "MXfold2 T2 family-wise, bpRNA-new",
            "A01-F3-TestSetA": "MXfold2 F3 TestSetA",
            "A01-F3-TestSetB": "MXfold2 F3 TestSetB",
            "A02-ArchiveII": "UFold F2 ArchiveII (393)",
            "A02-TS0": "UFold F3 TS0"}
    short = {"B1f_transfer_filtered": "1-NN transfer", "B3_retrieval_or_fold": "retrieval or fold"}
    rows = []
    for _, r in d.iterrows():
        ci = (f"[{r.paired_ci_low:+.3f}, {r.paired_ci_high:+.3f}]"
              if pd.notna(r.paired_ci_low) else "--")
        diff = f"{r.paired_diff_proposed_minus_baseline:+.3f}" if pd.notna(
            r.paired_diff_proposed_minus_baseline) else "--"
        rows.append([name.get(r.comparison_id, r.comparison_id), short[r.baseline],
                     f"{r.proposed_published:.3f}",
                     f"{r.best_competitor_value:.3f}",
                     f"{r.baseline_value:.3f}", f"{r.original_margin:+.3f}",
                     f"{r.audited_margin:+.3f}", f"{diff} {ci}",
                     "" if pd.isna(r.paired_n_cluster) else f"{int(r.paired_n_cluster)}",
                     r.verdict.replace("_", " ")])
    header = ["comparison", "baseline", "proposed", "best comp.", "baseline",
              "orig. margin", "audited margin", "paired difference, 95% CI",
              "clusters", "verdict"]
    align = "|:--|:--|--:|--:|--:|--:|--:|:--|--:|:--|"
    return ("Table 3. Each audited paper's own comparisons with the baselines inserted. The "
            "paired difference is proposed minus baseline over the sequences both "
            "scored, bootstrapped over Rfam family clusters. A lead that is lost "
            "does not make the original claim false where that claim named its "
            "competitors. The best competitor is named in @fig-audit. Cluster counts are "
            "Rfam families plus unassigned singletons, except on ArchiveII, where "
            "they are that benchmark's own nine family labels. UFold's TS0 best "
            "competitor, SPOT-RNA at 0.619, is derived from the 5.7% improvement "
            "the paper states rather than transcribed, the paper printing no "
            "absolute value for it.\n\n"
            + md_table(header, rows, align)
            + "\n: {tbl-colwidths=\"[18,10,7,7,7,7,8,18,6,12]\"}\n")


def table4() -> str:
    """ArchiveII split by whether the test sequence is in the training split.

    The exposure counts and the accuracy are two separate facts until they are
    crossed, and this crosses them.  Intervals are over ArchiveII's own family
    labels, of which the three strata hold six, three and nine, so they are
    wide by construction and the point estimates carry most of the message.
    """
    d = pd.read_csv(REPO / "results/tables/archiveII_exposure_strata.tsv", sep="\t")
    rows = [[r["exposure"], f"{r['n']}", f"{r['n_families']}",
             f"{r['UFold']:.3f}", f"{r['1-NN transfer']:.3f}",
             f"{r['retrieval or fold']:.3f}", f"{r['RNAfold']:.3f}",
             (f"{r['UFold - 1-NN transfer']:+.3f} ["
              + ", ".join(f"{float(x):+.3f}" for x in
                          r['1-NN transfer CI'].strip('[]').split(', ')) + "]")]
            for r in d.to_dict("records")]
    header = ["exposure", "n", "families", "UFold", "1-NN transfer",
              "retrieval or fold", "RNAfold", "UFold - transfer, 95% CI"]
    caption = (
        "Table 4. UFold's ArchiveII subset split by whether the test sequence "
        "occurs in the training split, scored under UFold's own rule. Intervals "
        "are bootstrapped over ArchiveII's own family labels, of which the three "
        "strata hold six, three and nine, so they are wide by construction. The "
        "retrieval pool is the RNAStrAlign distribution released with MXfold2, "
        "not UFold's own unreleased split.")
    return (caption + "\n\n| " + " | ".join(header) + " |\n"
            + "|:--|--:|--:|--:|--:|--:|--:|:--|\n"
            + "\n".join("| " + " | ".join(r) + " |" for r in rows)
            + "\n: {tbl-colwidths=\"[21,5,7,8,11,13,8,22]\"}\n")


# The Japanese manuscript carries the same tables with translated captions;
# the cells come from the same call, so the two languages cannot drift apart.
CAPTION_JA = {
    1: ("表 1. 訓練 RNA 1 本の複製が到達する水準。各ベンチマーク自身の採点コードで"
        "採点した。1-NN transfer があらかじめ宣言した主要ベースライン、"
        "random template は陰性対照である。ここでの F は各論文自身の平均規則で、"
        "空の予測は 0 と数える。表 2 の転写 F の中央値は未定義を除いた完全一致 F1 で、"
        "両者はセル単位で比較できない。"),
    2: ("表 2. 各テスト集合が、評価に使われる訓練集合と何を共有しているか。"
        "配列を共有していること自体はベンチマークの性質であって手法への判定ではない。"
        "参照構造まで一致する 3 列目だけが direct label exposure である。"
        "最後の列は参照対を 1 つ以上持つ配列についての完全一致 F1 の中央値であり、"
        "表 1 の平均規則とは異なる。"),
    3: ("表 3. 監査した各論文自身の比較にベースラインを挿入したもの。"
        "対応のある差は両者が採点した配列上での proposed − baseline で、"
        "Rfam 族クラスタでブートストラップした。"
        "優位が失われても、その主張が競合手法を名指ししていた場合、"
        "原著の主張が偽になるわけではない。最良の競合は @fig-audit に示す。"
        "クラスタ数は Rfam 族に未割り当ての singleton を加えたものだが、"
        "ArchiveII だけはそのベンチマーク自身の 9 つの族ラベルである。"
        "UFold の TS0 における最良競合 SPOT-RNA の 0.619 は、"
        "論文が絶対値を載せていないため、論文の述べる 5.7% の改善から導出した値であり、"
        "転記した値ではない。"),
    4: ("表 4. UFold の ArchiveII 部分集合を、テスト配列が訓練分割に現れるか"
        "どうかで分けたもの。採点は UFold 自身の規則による。"
        "区間は ArchiveII 自身の族ラベルでブートストラップしており、"
        "3 層の族数はそれぞれ 6、3、9 である。したがって区間は構造的に広い。"
        "検索プールは UFold 自身の (未公開の) 分割ではなく、"
        "MXfold2 とともに配布された RNAStrAlign 分布である。"),
}
HEADER_JA = {
    "test set": "テスト集合", "training set": "訓練集合", "n": "n",
    "1-NN transfer": "1-NN transfer", "retrieval or fold": "retrieval or fold",
    "RNAfold": "RNAfold", "random template": "random template",
    "test set and training set": "テスト集合と訓練集合", "verbatim": "完全一致",
    "+ same structure": "構造も一致", "median identity": "同一性の中央値",
    "≥ 0.95": "≥ 0.95", "median transfer F": "転写 F の中央値",
    "comparison": "比較", "baseline": "ベースライン", "proposed": "提案手法",
    "clusters": "クラスタ数",
    "best comp.": "最良競合", "orig. margin": "original margin",
    "audited margin": "audited margin",
    "paired difference, 95% CI": "対応のある差と 95% CI", "verdict": "判定",
    "exposure": "露出", "families": "族数",
    "UFold": "UFold", "UFold - transfer, 95% CI": "UFold − 転写と 95% CI",
}
CELL_JA = {"same sequence and structure": "同一配列かつ同一構造",
           "same sequence only": "同一配列のみ",
           "not in training": "訓練集合にない"}
VERDICT_JA = {"supported flip": "支持された逆転", "lead retained": "優位を保持",
              "numeric flip unsupported": "数値上の逆転 (支持されず)", "numeric flip": "数値上の逆転", "tie within rounding": "丸めの範囲で同点"}


def to_japanese(md: str) -> str:
    """Swap the caption, the header row and the verdict words; leave numbers."""
    lines = md.split("\n")
    body = [l for l in lines[1:] if l.strip()]
    header = body[0]
    cells = [c.strip() for c in header.strip("|").split("|")]
    body[0] = "| " + " | ".join(HEADER_JA.get(c, c) for c in cells) + " |"
    for i, l in enumerate(body):
        for en, ja in list(VERDICT_JA.items()) + list(CELL_JA.items()):
            l = l.replace("| " + en + " |", "| " + ja + " |")
        body[i] = l
    return "\n".join(body) + "\n"


def main() -> None:
    for i, fn in enumerate((table1, table2, table3, table4), start=1):
        md = fn()
        (OUT / f"_table{i}.md").write_text(md)
        (OUT / f"_table{i}_ja.md").write_text(CAPTION_JA[i] + "\n\n" + to_japanese(md))
        print(f"wrote {OUT / f'_table{i}.md'} and its Japanese twin")


if __name__ == "__main__":
    main()
