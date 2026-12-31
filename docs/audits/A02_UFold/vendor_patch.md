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
