# CLAUDE.md — rba-experiments5 (RBA5)

## 何をしている repository か

RNA 二次構造予測の **後ろ向きベンチマーク監査 (Retrospective Benchmark Audit)**。
過去の論文が実際に行ったベンチマークを復元し、そこに欠落していた比較対象
（とくに **1-NN structure transfer**: 訓練集合から最も配列が似た RNA を 1 本選び、
その既知の塩基対をアラインメント経由でテスト RNA に写すだけの手法）を挿入して、
元の論文の結論がどこまで維持されるかを調べる。

全手法を新しい共通データセットで走らせてランキングを作る研究では **ない**。
監査の単位は「論文の主張」であり、データセットではない。

## 不変の約束

- 数値は必ず実験結果から追跡可能にする。図表に架空の値を入れない。
- 引用・DOI・原著の主張を捏造しない。原文を引用するときは取得した全文から引く。
- 外部事前登録はしていない。`preregistered` と書かない。
- 解析方針の変更は `docs/amendments.md` に日付・理由・その時点で見た結果とともに記録する。
- 「相同性がある」ことだけを理由に data leakage と断定しない（`docs/analysis_plan.md` §7 の分類を使う）。
- 深層学習の敗北を前提にしない。厳しい条件で優位を保った手法は成果として報告する。
- 熱力学の nearest-neighbour energy model と混同させないため、本文では常に
  **1-NN structure transfer** と書く（`1-NN` 単独で使わない）。

## 配置

```
docs/analysis_plan.md     本解析前に固定した方針（主評価項目・採択基準・判定規則）
docs/novelty_assessment.md 競合研究との差分
docs/amendments.md        計画変更履歴
docs/blockers.md          実行できなかった案件と理由コード
docs/data_dictionary.md   データの出典・版・取得日・チェックサム
docs/literature/          検索ログ、スクリーニング、論文台帳
docs/audits/<ID>/         論文 1 報の監査（meta.yaml に引用付きの主張、claims.tsv）
src/rba5/                 ライブラリ（形式変換・採点・構造転写・類似度）
scripts/                  実行スクリプト（数字を作るものはすべてここ）
results/tables/           集計 TSV
results/plot_data/        図の source data
results/figures/          図
tests/                    ユニットテスト
manuscript/               paper.qmd / paper_ja.qmd / references.bib / supplementary.qmd
```

大規模データは git に入れない。`RBA5_DATA_ROOT`（既定 `/data/rba5`）の下。

## 計算環境

```bash
source /data/conda/miniforge3/etc/profile.d/conda.sh
conda activate rba5-py     # ViennaRNA 2.8.0, mmseqs2, blast+, infernal 1.1.5, parasail, edlib
export RBA5_DATA_ROOT=/data/rba5
```

GPU は NVIDIA L40S が 1 枚。新しいインスタンスや有料 GPU を勝手に起動しない。

## 全文の取得

Nature と PMC は WebFetch から読めない（ログイン / reCAPTCHA）。
`scripts/literature/fetch_fulltext.py` が NCBI efetch (`db=pmc`) で JATS XML を取る。
取得物は `$RBA5_DATA_ROOT/literature/fulltext/` に置き、repository には入れない
（著作権物のため）。引用は必ずこの全文から行う。
