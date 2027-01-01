# データ辞書

取得日はすべて 2026-12-31 (UTC)。大規模データは git に入れず
`$RBA5_DATA_ROOT`（既定 `/data/rba5`）の下に置く。
配置は `raw/`（取得したままの圧縮物と SHA256SUMS）、`extract/`（展開物）、
`cache/`（計算の中間物）、`rerun/`（再実行した予測）、`variants/`（Phase 8 の訓練集合）。

## 1. 一次データ

### 1.1 MXfold2 配布データ (`raw/mxfold2_v011/`)

出典: https://github.com/mxfold/mxfold2 リリース v0.1.1 の添付物、および
https://doi.org/10.5281/zenodo.4430150。
MXfold2 の著者が評価に使った `.lst` ファイルがそのまま入っているので、
分割はこちらで作り直さず、著者のリストをそのまま使う。

| ファイル | sha256 (先頭16) | 中身 |
|---|---|---|
| `bpRNA.tar.gz` | `69dc58fe6cfdf1ec` | TR0 / VL0 / TS0 (canonicals) |
| `bpRNAnew.tar.gz` | `0d1959ac93e2b15a` | bpRNA-new (nr500, canonicals) |
| `Rivas.tar.gz` | `4ec63e183ef21cdc` | TrainSetA / TestSetA / TrainSetB / TestSetB |
| `archiveII.tar.gz` | `633bc50f8e9381f7` | ArchiveII |
| `RNAStrAlign.tar.gz` | `48ca0d41337bcaf0` | RNAStrAlign (600 nt 以下の訓練分割) |
| `models-0.1.1.tar.gz` | `c536558a33e18a71` | 学習済み重みと設定 |

**重みについての注意。** `models-0.1.1.tar.gz` には評価条件ごとの重みが
入っており、`pip install mxfold2` が既定で使う重みとは別物である。
論文 Table 2 の TS0 / bpRNA-new 行は `TR0-canonicals.{conf,pth}`、
Figure 3 の TestSetA / TestSetB 行は `TrainSetA.{conf,pth}` で再現した。
既定重みを使うと数値は一致しない。

### 1.2 Rfam 15.2 (`raw/rfam15.2/`)

出典: https://ftp.ebi.ac.uk/pub/databases/Rfam/15.2/。
`Rfam.cm.gz` (`12ee654602c581f5`) は 4,336 モデル（`ACC` 行 8,672 = 2 行/モデル）で
Rfam 15.2 の公称数と一致する。`cmpress` で索引化して使う。
clan は `Rfam.clanin`（`cmscan --clanin` 用）と
`clan_membership.txt.gz` (`3fb1b2d0db7ffab1`) から取る。

族・クランの割り当ては
`cmscan --cut_ga --rfam --nohmmonly --clanin --fmt 2` の clan competition 後の
ヒットを使い、ヒットのない配列は `unknown` とする。
**`unknown` 同士をひとつのクランにまとめない。`unknown` を独立性の証拠にしない。**

## 2. データセットの実測値

`results/tables/dataset_summary.tsv`（`scripts/data/summarize_datasets.py` が生成）。
件数はいずれも原著の記載と一致する。

| データセット | n | 長さ中央値 | 原著の記載 |
|---|---|---|---|
| TR0 | 10,814 | 105 | Singh et al. 2019 / MXfold2 と一致 |
| VL0 | 1,300 | 106 | 同上 |
| TS0 | 1,305 | 109 | 同上 |
| bpRNA-new | 5,401 | 92 | Sato et al. 2021 と一致 |
| TrainSetA | 3,166 | 114 | Rivas et al. 2012 と一致 |
| TestSetA | 592 | 74 | 同上 |
| TrainSetB | 1,094 | 100 | 同上 |
| TestSetB | 430 | 109 | 同上 |
| ArchiveII | 3,966 | 120 | Sloma & Mathews 2016 と一致 |
| RNAStrAlign600-train | 20,923 | 117 | MXfold2 配布物の分割 |

## 3. 注釈の欠陥と修復

RNAStrAlign の bpseq にのみ、次の三種の欠陥がある。
他の 9 データセットはいずれも 0 件であることを確認済み。

1. **相手が `-1` の行**: 11 ファイル 13 行。該当塩基を unpaired として読む。
2. **番号が 1 から始まらない**: 17 ファイル（2〜4 から始まる）。
3. **番号に内部の欠落**: 43 ファイル（例 112 の次が 114）。

2 と 3 はいずれも「存在する行を 1 から振り直し、相手番号を同じ写像で翻訳し、
翻訳できない相手は落として数える」方式で読む。修復件数は
`results/tables/dataset_summary.tsv` の
`n_invalid_partner_repairs` (13) と `n_files_with_index_gaps` (56) に出る。

さらに 44 個の basename が族ディレクトリ間で重複する
（例 `Baci.cere._AE017194` が `SRP_database/long_bacterial/` と `tmRNA_database/` の両方）。
ID は親ディレクトリ名で曖昧性を解消する。

**A01 の監査はこのデータセットを使っていないので、上記の修復は A01 の数値に影響しない。**

## 4. 本文献の全文

`$RBA5_DATA_ROOT/literature/fulltext/` に JATS XML で置く。著作権物のため
repository には入れない。取得は `scripts/literature/fetch_fulltext.py`
（Europe PMC search で解決し、NCBI efetch `db=pmc` で取得）。
台帳は `docs/literature/fulltext_ledger.tsv`。

Nature 本体と PMC の HTML はログイン / reCAPTCHA で読めず、
Europe PMC の `fullTextXML` は HTTP 500 を返す。
引用はすべて取得した XML から行う。

## 5. 派生物

| パス | 作ったもの | スクリプト |
|---|---|---|
| `results/tables/neighbours/<test>_vs_<train>.tsv.gz` | 各テスト RNA の最近傍（全探索、上位 k） | `scripts/similarity/compute_neighbours.py` |
| `results/tables/rfam/rfam_<dataset>.tsv` | 族・クラン割り当て | `scripts/annotation/assign_rfam.py` |
| `results/tables/clusters_<dataset>_rfam.tsv` | ブートストラップの再抽出単位 | `scripts/annotation/make_clusters.py` |
| `results/predictions/<test>_from_<train>.tsv.gz` | ベースライン B0–B5 の 1 配列ごとの採点 | `scripts/baselines/run_baselines.py` |
| `results/tables/null_identity_<test>_<train>.tsv` | 二連ヌクレオチドシャッフルした訓練集合に対する最大同一性 | `scripts/similarity/null_identity.py` |
| `results/tables/claim_audit_<audit>.tsv` | 主張ごとの original / audited margin | `scripts/audit/claim_audit.py` |
| `results/plot_data/pair_decomposition_<test>_<model>.tsv` | 塩基対単位の分解 | `scripts/analysis/pair_decomposition.py` |
| `results/tables/sincfold/table_with_baseline.tsv` | sincFold 公開予測の再採点 (Tier C) | `scripts/audit/sincfold_tier_c.py` |
| `results/tables/sincfold/per_sequence_f1.tsv.gz` | 同、配列ごとの `f1_strict` | `scripts/audit/sincfold_tier_c.py` |
| `results/tables/sincfold/verdict.tsv` | 同、首位との対応のある比較を含む判定 | `scripts/audit/sincfold_tier_c.py` |
| `results/tables/sincfold/reevaluation_gap.tsv` | 先方の MXfold2 と原著値の差の分解 | `scripts/audit/sincfold_reevaluation_gap.py` |
| `results/tables/scoring_rules_<test>.tsv` | 4 つの公表採点規則でのベースライン | `scripts/audit/scoring_rules.py` |
| `results/tables/consensus_provenance_<set>.tsv` | Rfam 12.2 コンセンサス射影と正解構造の一致 | `scripts/analysis/consensus_provenance.py` |
| `results/tables/shared_consensus_pairs_TS0.tsv` | 正解転写対のうち双方が同一カラム由来の分 | `scripts/analysis/shared_consensus_pairs.py` |
| `results/plot_data/family_vs_identity_TS0.tsv` | F0–F6 の条件別転写 (F4 は厳密) | `scripts/analysis/family_vs_identity.py` |
| `results/plot_data/family_within_candidates_TS0.tsv.gz` | 同一 family 候補 135,492 件の全転写 | `scripts/analysis/family_vs_identity.py` |
| `results/plot_data/three_way_pairlevel_<test>_<model>.tsv.gz` | 塩基対ごとの属性と発見手法 | `scripts/analysis/three_way_pairs.py --pairs-out` |
| `results/tables/unique_pairs_contrasts_<test>.tsv` | 独自寄与の対応のある差と層別 | `scripts/analysis/unique_pairs_contrasts.py` |
| `results/tables/unique_pairs_by_type_<test>.tsv` | 独自寄与の塩基対種類別 | `scripts/analysis/unique_pairs_by_pair_type.py` |
| `results/tables/removal_estimands.tsv` | 除去実験の 3 つの推定量 | `scripts/ablation/summarize_removal.py` |
| `results/tables/tier_d_audit.tsv` | 公表集計値の監査 (アンカー判定を含む) | `scripts/audit/tier_d_audit.py` |

### 第 4 ラウンドで追加した成果物

| ファイル | 内容 | 生成スクリプト |
|---|---|---|
| `results/tables/rnallm/reproduction.tsv` | Zablocki 2025 の公開スコア表との一致 (35/35, 1e-9) | `scripts/audit/rnallm_reproduce.py` |
| `results/tables/rnallm/row_order_check.tsv` | 原著の行順 zip が ID 結合と一致するかの検証 (119 件) | 同上 |
| `results/tables/rnallm/per_sequence_<設定>.tsv` | 7 手法 × 5 設定の配列別 F1 | 同上 |
| `results/predictions/rnallm/<設定>.tsv.gz` | B1 / B1f / B_exact の配列別予測と最近傍 | `scripts/audit/rnallm_baselines.py` |
| `results/predictions/bpfold/<テスト集合>.tsv.gz` | 同上、BPfold の 12,783 本の鋳型に対して | `scripts/audit/bpfold_baselines.py` |
| `results/tables/bpfold/bpfold_rescored.tsv` | BPfold 公開予測の再採点 (5 テスト集合) | `scripts/audit/bpfold_tier_c.py` |
| `results/tables/sincfold/per_sequence_*.tsv` | sincFold 公開予測の再採点 (12 / 6 / 12 手法) | `scripts/audit/sincfold_nonts0.py` |
| `results/tables/exact_overlap_audit.tsv` | OV0–OV8 の fold 別集計 | `scripts/audit/leakage_ladder.py` |
| `results/tables/exact_overlap_by_setting.tsv` | 同、設定別の合計 | 同上 + `leakage_ladder_bpfold.py` |
| `results/tables/exact_dictionary_baseline.tsv` | `B_exact` の被覆率と被覆部分の F1 | `scripts/audit/rnallm_strata.py` |
| `results/tables/strata_audit.tsv` | 固定予測の層別再評価 (層 A–G) | 同上 |
| `results/tables/split_change_paired.tsv` | ランダム CV 対 family CV の対応のある差 | 同上 |
| `results/tables/split_change_by_family.tsv` | 同、family 別 | 同上 |
| `results/tables/master_audit.tsv` | 設定 × 手法の成績・順位・B1f との差 | `scripts/audit/build_master_tables.py` |
| `results/tables/benchmark_registry.tsv` | 評価設定の台帳 (重複テスト集合の明示を含む) | 同上 |
| `results/tables/rank_reversals.tsv` | 首位が入れ替わった比較のみ | 同上 |
| `results/tables/paper_level_summary.tsv` | 9 種類の勝敗集計と 5 つの感度分析 | 同上 |
| `results/tables/non_TS0_audit.tsv` | TS0 由来を除いた master_audit | 同上 |
| `results/tables/benchmark_overlap.tsv` | ベンチマーク間の配列重複 (非対称) | `scripts/audit/benchmark_overlap.py` |
| `results/tables/metric_anchors.tsv` | RNAfold アンカーによる評価条件の認定 | `scripts/audit/metric_anchor.py` |
| `results/tables/ablation/archiveii_onehot_retrain.tsv` | one-hot 再学習 5 腕 (§3-4)、run ごとの平均 F1 | `scripts/ablation/archiveii_retrain.py` |
| `results/tables/ablation/archiveii_onehot_by_seed.tsv` | 同、腕 × 訓練 seed の平均 F1 | `scripts/ablation/archiveii_retrain_contrasts.py` |
| `results/tables/ablation/archiveii_onehot_contrasts.tsv` | A−B / A−C / C−B / E−B / A−D、テスト RNA 単位で対応づけた family クラスタブートストラップ | `scripts/ablation/archiveii_retrain_contrasts.py` |

検証用スクリプト (数値を作らず、既存の成果物を突き合わせる)。

| スクリプト | 何を検証するか |
|---|---|
| `scripts/ablation/verify_removal_arms.py` | B が条件の定義通りの集合を除去し、各対照が同数を除去しつつ B を再現しないこと。ビルダーを import しない |
| `scripts/audit/check_manuscript_numbers.py` | 原稿中の数値が結果ファイルから再計算した値と一致すること、および英日 2 稿が食い違わないこと |

外部データの出典。

| データ | 出典 | 取得日 |
|---|---|---|
| Rfam 12.2 seed alignment | `https://ftp.ebi.ac.uk/pub/databases/Rfam/12.2/Rfam.seed.gz` (2016-12-15) | 2026-12-31 |
| Rfam 12.2 clan 情報 | `https://ftp.ebi.ac.uk/pub/databases/Rfam/12.2/Rfam12.2.claninfo` | 2026-12-31 |
| sincFold 公開予測・分割 | `github.com/sinc-lab/sincFold` commit `8916bfb` | 2026-12-31 |
| rna-llm-folding (Zablocki 2025) | `github.com/sinc-lab/rna-llm-folding` commit `278f5e3a9fe2551fca8819e6eb78b2785144f689` | 2027-01-01 |
| BPfold 公開予測 | `github.com/heqin-zhu/BPfold` release v0.2 `BPfold_test_results.tar.gz` | 2027-01-01 |
| BPfold データ・訓練索引 | 同 release `BPfold_data.tar.gz` (`data_index.yaml`) | 2027-01-01 |
| RNAret データセット | Zenodo 18313475 `dataset.tar.gz` | 2026-12-31 |

bpRNA の Rfam 由来構造の生成手順は原著 (PMC6009582) の記述による。
現行の family 判定 (Rfam 15.2, cmscan) と
正解構造生成時の release (Rfam 12.2) は別の変数として扱う。

同一性の定義は `docs/analysis_plan.md` §2 に固定した通り
（Needleman–Wunsch、一致 +1 / 不一致 −1 / gap open 5 / extend 1、
分母は末端ギャップを含むアラインメント全長、曖昧塩基は一致としない、T→U）。
