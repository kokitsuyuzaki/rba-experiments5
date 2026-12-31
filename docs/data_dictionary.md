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

同一性の定義は `docs/analysis_plan.md` §2 に固定した通り
（Needleman–Wunsch、一致 +1 / 不一致 −1 / gap open 5 / extend 1、
分母は末端ギャップを含むアラインメント全長、曖昧塩基は一致としない、T→U）。
