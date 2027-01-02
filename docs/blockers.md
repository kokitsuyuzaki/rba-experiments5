# 実行できなかった案件

理由コードは `docs/analysis_plan.md` §13 の定義による。

| コード | 意味 |
|---|---|
| `B-ACCESS` | 全文・補遺・データ・重みに到達できない |
| `B-LICENSE` | 再配布または再利用が許諾されていない |
| `B-COMPUTE` | 手元の計算資源で現実的な時間に終わらない |
| `B-INFO` | 原著に必要な情報の記載がなく、推定すると結論が変わりうる |
| `B-DEFECT` | 配布物に欠陥があり、修復すると原著と同じものを測れない |
| `B-SCOPE` | 計画の範囲外と判断した |

---

## BL-01 `B-ACCESS` Nature 本体と PMC の HTML が読めない

Nature は `idp.nature.com` へ HTTP 303 を返し、PMC は 200 で reCAPTCHA の
中間ページを返す。figshare は 403。Europe PMC の `fullTextXML` は HTTP 500。

**回避**: NCBI efetch (`db=pmc`) が JATS XML を返す。
`scripts/literature/fetch_fulltext.py` がこの経路を使う。
これで本研究が引用する全文はすべて取得できた。
**未解決なのは PMC に収載されていない文献だけ**（BL-02, BL-03）。

## BL-02 `B-ACCESS` CHANRG と Shifu の全文を取得できていない

- CHANRG, arXiv:2603.22330, Chen et al., 2026-03-20
- Shifu, bioRxiv 10.64898/2026.07.15.738762, Galvez & Vicens, 2026-07-16

いずれもプレプリントで PMC に入っていない。
要旨と公開ページから読み取れた軸だけを `docs/literature/competitors.tsv` に入れ、
読めていない軸は `no` ではなく `unknown` とした。

**影響**: 新規性の主張のうち、この 2 報が先行している可能性が残る部分がある。
`docs/novelty_assessment.md` §4 に、査読版が出た場合の対応を書いた。

## BL-03 `B-ACCESS` "Gauging Generalizability" (2026) が解決できない

仕様書が挙げた文献のうち、
「Deep Learning for RNA Secondary Structure Determination: Gauging Generalizability…」
は Europe PMC でも Crossref でも一致する記録が出ない。
誤った書誌か、未公開か、題が異なる。
**捏造しないため、この文献は競合行列に入れず、本文でも引用しない。**

**2026-12-31 解消。** 候補プール 609 件を機械的にスクリーニングし直したところ
(`scripts/literature/screen_candidates.py`、`docs/literature/screening.tsv`)、
この論文が PMC12990807 / PMID 41513406 / doi:10.1261/rna.080846.125 として解決した。
NCBI efetch で全文を取得し、競合行列に 9 行目として追加、
`docs/novelty_assessment.md` §5 に影響を記録した。
捏造を避けるために引用を控える必要はもうない。

## BL-04 `B-ACCESS` ERNIE-RNA の事前学習コーパスが 403

figshare が 403 を返す。Phase 11 の「事前学習コーパスとの完全一致率」は、
ERNIE-RNA については測れない。**「情報不足」と書き、重複がないとは書かない。**

## BL-05 `B-DEFECT` RNAStrAlign の bpseq に注釈欠陥がある

相手 `-1` が 13 行、番号が 1 から始まらないファイルが 17、
内部に番号の欠落があるファイルが 43、族ディレクトリ間で重複する basename が 44。
詳細と修復方針は `docs/data_dictionary.md` §3。

**影響**: 修復なしには読み込めないので修復した。修復件数は
`results/tables/dataset_summary.tsv` に出す。
**A01 の監査はこのデータセットを使っていないので、A01 の数値には影響しない。**
RNAStrAlign を訓練集合とする監査（UFold, E2Efold 系）では、
原著が同じ欠陥をどう扱ったかが不明なので、その監査は Tier を下げる。

## BL-06 `B-COMPUTE` 基盤モデルの事前学習からの再実行はしない

RNA-FM, RiNALMo, ERNIE-RNA などを事前学習からやり直すのは、
GPU 1 枚（NVIDIA L40S）では現実的でない。
仕様書どおり、公開された重み・埋め込み・コーパスだけを使う。

## BL-07 `B-INFO` MXfold2 の Methods と実装で SEN の定義が食い違う

論文の Methods は `SEN = TP/(TP+TN)` と印字しているが、
配布された `compbpseq.py` は `TP/(TP+FN)` を計算する。
`docs/audits/A01_MXfold2/meta.yaml` の scoring ブロックに記録した。

**扱い**: 実装のほうを採用する（公表値を再現するのは実装の側である。
実測でも `TP/(TP+FN)` で 4 行すべてが小数第 3 位まで一致した）。
本文では食い違いを注記するにとどめ、誤りとは断定しない。

## BL-08 `B-INFO` SPOT-RNA の行の訓練条件が表と本文で食い違う

MXfold2 Table 2 は SPOT-RNA の行を「TR0 で訓練」と記しているが、
SPOT-RNA の原著は転移学習（TR0 の後に PDB 由来の TR1 で追加学習）を行っている。
`docs/audits/A01_MXfold2/meta.yaml` の脚注に記録した。

**扱い**: 公表値はそのまま転記し、「この行だけ訓練条件が他と揃っていない」と注記する。
公表値を書き換えない。

---

## BL-09 Phase 8 の再学習が GPU の空きを待っている (B-COMPUTE)

**事象**: 近縁除去とランダム除去対照の再学習 (E0, E4–E7、各腕 3 シード)
を投入したが、mxfold2 の学習が `torch.cuda.OutOfMemoryError` で落ちる。

**原因**: このインスタンスの GPU は NVIDIA L40S が 1 枚で、
別プロジェクト (rba-experiments4 の `studies/N0011`) が同じ GPU を使っており、
44.4 GiB のうち空きが 3–4.5 GiB しかない。
mxfold2 の学習 1 本が約 3 GiB を確保し、長い配列で尖ると足りなくなる。

**対処**: 新しいインスタンスや有料 GPU は起動しない (CLAUDE.md の約束)。
他プロジェクトのジョブも止めない。
代わりに `scripts` の起動ラッパに GPU 空き容量の待機ループを入れ、
6 GiB 以上空いたら 1 本ずつ走らせる (最大 12 時間待つ)。
条件の順序は E0 → E6 (同族) → E4 → E5 → E7 とし、
先に終わったものから解釈できるようにした。各除去腕は対照腕なしでは意味がないので、
条件ごとに腕をまとめて走らせる。

**2026-12-31 07:30 追記 — CPU で迂回する。**
GPU は 1 時間以上 0 GiB のままなので、遊んでいる CPU で走らせることにした。
計測したところ CPU は GPU の約 15.6 倍遅い
(200 本 1 epoch が 171 s 対 11 s)。
TR0 全体 3 epoch で 1 本あたり約 8 時間、
6 スレッド × 5 本並列で全体も約 8 時間である。

**device を跨いだ比較はしない。** 数値が device で微妙に変わりうるためである。
そこで条件群ごとに device を固定し、出力先を分けた。

| 出力先 | device | 条件 |
|---|---|---|
| `runs_cpu` | CPU | E0 + E6 (同族除去、B 腕と C 腕 3 シード) |
| `runs_gpu` | GPU (空き待ち) | E0 + E4 + E5 + E7 |

CPU 側に E6 を置いたのは、これが見出しになる条件であり、
かつ除去腕と対照腕が揃って初めて意味を持つ 1 群だからである。
GPU 側にも独自の E0 を置いてあるので、どちらの群も内部で完結している。

**付随して判明した運用上の誤り**: 最初の 2 回の起動では、
前の試行のランチャ (PID 2393447 / 2393461 / 2409688) が生き残ったまま
同じ出力先に書き込んでおり、こちらがその出力先を消してしまった。
自分のプロセスだけを停止してから出力先を作り直した。
同じ GPU を使う他プロジェクトのジョブには触れていない。

**現状**: CPU 側は実行中、GPU 側は待機中。本稿の版には Phase 8 の数値は入っていない。
図とその source data を作るスクリプト (`scripts/figures/figure5_removal.py`) は
用意してあり、結果が揃えばそのまま走る。

**付随して分かったこと**: 変種を作った時点で、
TR0/TS0 の組では完全一致と同一性 90% 以上の除去が 1 本も取り除かないことが分かった。
E1・E2 はこの組については空振りの条件であり、そう報告する。

---

## BL-10 EternaFold がベンチマーク規模で走らない (B-DEFECT)

**事象**: `rba5-py` に入れた conda ビルドの `eternafold predict` が、
72 nt の tRNA 1 本で 400 秒のタイムアウトに達する。
同じ環境・同じ時刻の `contrafold predict` は同じ配列を 0.02 秒で返す。
`--params` で `contrafold.params.complementary` を明示しても変わらない。

**計測**: 2026-12-31。負荷平均 27 の状態で測っており、混雑のせいではない。
同一プロセス内で contrafold が 0.02 秒だったことがその証拠である。
初回の計測 (5 本、`logs` の timing probe) では 1 本あたり 1800 秒だった。
この速度では TS0 (1,305 本) に数週間かかる。

**影響**: **現時点の結果には影響しない。**
EternaFold は監査した 2 報 (A01 MXfold2, A02 UFold) のどちらの比較表にも
競合として現れず、本文・補足のいずれにも登場しない。
計画書が必須としている疑似ラベル生成器の再実行 (B4) は CONTRAfold であり、
これは正常に動作して bpRNA-new を 0.6388 で採点済みである。

**将来の影響**: EternaFold を競合に含む表 (たとえば Szikszai et al. 2026 の比較) を
監査対象に加える場合は、このビルドを捨てて著者の配布物から入れ直す必要がある。
その時点で解決すべき問題として記録しておく。

---

## B-08 (2026-12-31) 表の triage で候補に挙がったが挿入できなかった論文

`scripts/literature/triage_tables.py` が、取得済み全文 83 報の全表を
ベンチマーク・アンカー・指標で分類した。
第 1 位バケット (本研究のベンチマーク + 熱力学アンカー + F1) は 7 報 15 表。
うち挿入できたのは 2 報 (BPfold, TrioFold)。
残りを挿入しなかった具体的理由を記録する。

| 論文 | PMCID | 表 | 理由コード | 具体的理由 |
|---|---|---|---|---|
| ERNIE-RNA | PMC12627772 | Table 1, 2 | `scoring_rule_differs` | RNAfold が TS0 で 0.492、bpRNA-new で 0.614。こちらは 0.508013 と 0.616633。採点規則か対象集合が違う。既に Tier D に記録済み |
| NTFold | PMC12845834 | Table 4 (TS0) | `scoring_rule_differs` | RNAfold 0.536 対 こちら 0.508013 |
| NTFold | PMC12845834 | Table 2, 3 | `baseline_pool_differs` | RNAStralign / ArchiveII。後述の BPfold と同じ理由 |
| SPOT-RNA-2D | PMC9364379 | Table 1, 3 | `different_task` | 距離ベース contact map であり二次構造の塩基対ではない |
| SPOT-RNA | PMC6881452 | Table 2–4 | `test_set_not_held` | TS1/TS2/TS3 (PDB 由来)。こちらはこの分割の参照構造も訓練集合も持っていない |
| CNNfold | PMC8812003 | Table 2, 3 | `baseline_pool_differs` | RNAStralign の sequence-wise CV。CV の各 fold の訓練集合が復元できないため、同一条件のテンプレート集合を作れない |
| DSRNAFold | PMC12203912 | Table 1 | `no_anchor` | TS0 列に RNAfold 行がない。CONTRAfold 0.541 / LinearFold 0.530 はあるが、こちらはこの 2 つを TS0 で採点していないので採点規則を照合できない |
| 2dRNA-LD | PMC8838716 | Table 3 | `metric_not_F1` | STY / PPV / MCC のみ。長さ区間別で F1 がない |

**BPfold の ArchiveII 列について。**
アンカーは一致する (RNAfold 0.577 対 こちらの 0.5772、n=3966 も一致)。
挿入しなかったのは採点規則の問題ではなく**テンプレート集合**の問題である。
既存の ArchiveII ベースラインは RNAStrAlign を鋳型プールとしており、
これは BPfold が使った訓練集合ではない。
そのまま入れれば別の問いに答えることになる。
TR0 を鋳型プールとした ArchiveII ベースラインを計算中であり、
完了すれば同一条件で挿入できる。

**水増ししないこと。**
仕様の「10 報に届かなくても比較条件を緩めて水増ししない」に従い、
アンカーが一致しない表・指標が違う表・訓練集合を復元できない表は
挿入せず、ここに理由とともに残す。
1 報の複数の表や 1 つのテスト集合の反復は独立した証拠として数えない。

## B-09 (2027-01-01) ラウンド 4 で調査し、条件を認定できなかった表

`B-NOANCHOR` / `B-INFO`。いずれも全文・表・公開物まで確認したうえで、
**比較条件を緩めてまで挿入することはしなかった**。

| 論文 | PMCID | 表 | テスト集合 | 原著 RNAfold | 当方の測定 | 差 | 理由コード |
|---|---|---|---|---|---|---|---|
| NTFold (2026) | PMC12845834 | 表 3 | ArchiveII | 0.631 | 0.580646 | +0.050 | `no_anchor` |
| NTFold (2026) | PMC12845834 | 表 2 | RNAStralign | 0.540 | 0.634859 | −0.095 | `no_anchor` |
| NTFold (2026) | PMC12845834 | 表 4 | TS0 | 0.536 | 0.508013 | +0.028 | `no_anchor` |
| CNNfold (2022) | PMC8812003 | 表 3 | ArchiveII | 0.592 | 0.580646 | +0.011 | `no_anchor` |
| CNNfold (2022) | PMC8812003 | 表 2 | RNAStralign | 0.540 | 0.634859 | −0.095 | `no_anchor` |
| SPOT-RNA (2019) | PMC6881452 | 表 2–4 | TS1/TS2/TS3 | --- | --- | --- | `test_set_not_held` |
| SPOT-RNA-2D (2022) | PMC9364379 | 表 1,3 | TS1/TS2/TS3 | --- | --- | --- | `different_task` (contact map) |

### 記録しておくべき副産物

NTFold の表 2 と CNNfold の表 2 は、RNAStralign のベースライン行が
**バイト単位で一致する**: Mfold 0.420 / RNAfold 0.540 / RNAstructure 0.550 /
CONTRAfold 0.633 / LinearFold 0.609 / E2Efold 0.821。
2 報は独立にベースラインを走らせたのではなく、共通の出典 (E2Efold 系列) から
転記している。その転記値と、同じ名前のテスト集合に対する当方の独立測定との差は
0.095 ある。

これは「どちらが正しいか」の問題ではない。RNAStralign という名前が
複数の異なる分割を指しており、**ベースライン行の転記は評価条件の証拠にならない**
ということである。本プロジェクトが RNAfold をアンカーとして要求し、
アンカーが合わない表に何も挿入しないのは、まさにこの理由による。

`docs/analysis_plan.md` §4 の採択基準は変更していない。
10 報という目標に届かないことを理由に基準を緩めることはしない。

## GPU 競合により落ちた再学習 run (2027-01-01)

理由コード `gpu_contention`。

`scripts/ablation/archiveii_retrain.py` の 15 run のうち、訓練 seed 1 の
腕 A–D (4 run) は完了したが、腕 E と訓練 seed 2・3 の run は
`RuntimeError: CUDA error: out of memory` で落ちた。
ログ (`logs/archiveii_retrain.log`) に現れるのは
`NVML_SUCCESS == nvmlInit_v2_() INTERNAL ASSERT FAILED` だが、
これは PyTorch が out-of-memory を**報告しようとして**NVML を呼び、
そこで失敗したものである。直接確認した:

```
torch.cuda.is_available() -> True
torch.zeros(4, device='cuda') -> RuntimeError: CUDA error: out of memory
```

原因は L40S 1 枚を Phase 8 の MXfold2 アブレーション
(`scripts/ablation/train_mxfold2_variants.py`、E3_id80 変異体) と
同時に使ったことであり、両者を仲裁する仕組みがなかった。

併発している事象を 2 つ切り分けて記録する。いずれも原因ではない。

- `nvidia-smi` が `Driver/library version mismatch` を返す。
  カーネルモジュールは 620.70.06、ユーザ空間の `libnvidia-ml.so` は 620.70.10 で、
  実際に食い違っている。ただし CUDA 計算自体は動作しており
  (上記 `is_available() -> True`、Phase 8 の学習も継続している)、
  影響は `nvidia-smi` による監視ができないことにとどまる。
  解消にはカーネルモジュールの再読み込みが必要で、root 権限を要し、
  他プロジェクトの GPU ジョブを巻き込むため**実施しない**。
- ホスト RAM がほぼ枯渇していた (248 GB 中 245 GB 使用)。
  最大の消費者は別プロジェクト (RBA4) の 144 GB のプロセスである。
  **他プロジェクトのジョブは停止していない。**

対処: `scripts/ablation/requeue_retrain.sh` を detached で起動した。
MXfold2 側の学習が終わるまで待ってから、同じ grid を再実行する。
`archiveii_retrain.py` は完了済み run のマーカーを見て再利用するため、
落ちた run だけが走る。

本稿 (`manuscript/paper.qmd` §`sec-retrain`、`paper_ja.qmd` 同節、
`docs/final_report_ja.md` §17.9) は、完了した A−B / A−C / C−B のみを報告し、
E−B を未完として明示する。対照 E の代わりに C を使うことはしない。

## BL-11 KnotFold は配布物から評価条件を復元できない (B-DATA, 2027-01-02)

`github.com/gongtiansu/KnotFold` が配布するのは**識別子の一覧だけ**で、
配列も構造も付属しない。

```
dataset/TRAIN_list.txt    23,819 行
dataset/PKTest_list.txt    1,008 行
dataset/RFAMNEW_list.txt     471 行
```

中身は `AAAB01008807.1/11607145-11607220` のような Rfam 座標表記である。
件数は指示に記載された 23,819 / 1,009 / 472 とほぼ一致する
（PKTest と RFAMNEW は 1 行ずつ少ない。ヘッダ行の有無と思われるが、
原著と照合できないので差として記録するにとどめる）。

配列と構造を得るには、この座標から別途 Rfam ないし bpRNA を引き直す
必要がある。引き直した集合が原著の使ったものと同一である保証はなく、
**訓練集合とテスト集合を正確に復元できたとは言えない**。
§4 の「公開予測がないという理由だけで断念しない」には反しないが、
「訓練集合とテスト集合が正確に復元できる場合」という条件を満たさない。

重み (`weights/prior_*.pth`, `reference.pth`) は取得済みなので、
座標から配列を復元する経路が確立できれば Tier B で再開できる。
現時点では**取得不能**として扱う。

## BL-12 structRFM は推論が GPU の空き待ち (B-COMPUTE, 2027-01-02)

checkpoint (2.2 GB) と task data (3.7 GB) は取得済み。
ssp タスクの TS0 は本監査の TS0 と**識別子の集合として完全に一致**し
(1,305 本、`results/tables/structrfm/split_check.tsv`)、TR0 も 10,814 本で
一致、交差 0。条件は復元済みである。

欠けているのはモデル自身の予測だけで、GPU 1 枚が P3/P4 の再学習で
塞がっている。`results/tables/paper_ledger.tsv` では
`condition_rebuilt = True`, `b1f_inserted = False` とし、
**定量監査の論文数には数えていない**。
