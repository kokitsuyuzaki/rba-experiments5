# UFold の vendor copy に当てた変更

`/data/rba5/vendor/UFold-main/ufold_test.py` に 1 箇所だけ追加した。
評価そのものには触れていない。

```python
nt_exact_p, nt_exact_r, nt_exact_f1 = zip(*result_no_train)
# RBA5 patch: 環境変数 RBA5_UFOLD_PERSEQ が設定されていたら
# 1 配列ごとの precision / recall / f1 を TSV に書き出す
```

理由: `ufold_test.py` は平均しか印字しない。
平均同士を比べるのではなく、同じ配列の上で対応のある検定を行うために、
1 配列ごとの値が要る。スコアの計算式 (`evaluate_exact_new`) は変更していない。

## 2 箇所目: 曖昧塩基で落ちる

`ufold/data_generator.py` の `creatmat`:

```python
data = ''.join(['AUCG'[list(d).index(1)] for d in data])
```

曖昧塩基 (N) は one-hot が全 0 になるため `.index(1)` が
`ValueError: 1 is not in list` を投げる。
配布された状態では TS0 (17 本) と bpRNA-new (13 本) を採点できない。
ArchiveII には曖昧塩基が 0 本なので、ArchiveII の結果はこの変更の影響を受けない。

直下の `paired` は `defaultdict(int)` で、知らない記号には 0 を返す。
したがって全 0 の行を `'N'` に写すと、その位置の塩基対ポテンシャルが 0 になり、
他の位置は何も変わらない。これが最小の変更である。

## 3 箇所目: チェックポイントを環境変数で選べるようにする

`ufold_test.py` は TS1/TS2/TS3 以外に対して `models/ufold_train.pt` を
固定で読む。配布 drive には `ufold_train_alldata.pt` もあり、
論文の「UFold is trained only once based on all the training data for the
three testing experiments」がどちらを指すかは本文から確定できない。
そこで環境変数 `RBA5_UFOLD_MODEL` で選べるようにし、両方を走らせる。
既定値は配布時のままである。

ArchiveII は `ufold_train.pt` で F1 = 0.9104 となり公表値 0.91 と一致するので、
少なくとも ArchiveII についてはこれが該当するチェックポイントである。

## Patch 4: dump the predicted base pairs (2026-12-31)

`ufold_test.py` reports scores and discards the predictions. The commented-out
`get_ct_dict_fast` calls in the released file show the authors had a way to
write them and turned it off. To decompose which base pairs the model
contributes over the transfer baseline (analysis plan §10), the pairs
themselves are needed, so a block guarded by `RBA5_UFOLD_PAIRS` writes one
`<id>.pairs` file per sequence: upper triangle of the thresholded contact map,
1-based, tab separated, which is how the rest of this project writes pairs.

The block reads `map_no_train`, the same tensor `evaluate_exact_new` is given,
so the dumped pairs are by construction the ones that produced the reported
score. Nothing is changed when the variable is unset.
