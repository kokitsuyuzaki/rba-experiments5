表 1. 訓練 RNA 1 本の複製が到達する水準。各ベンチマーク自身の採点コードで採点した。1-NN transfer があらかじめ宣言した主要ベースライン、random template は陰性対照である。ここでの F は各論文自身の平均規則で、空の予測は 0 と数える。表 2 の転写 F の中央値は未定義を除いた完全一致 F1 で、両者はセル単位で比較できない。

| テスト集合 | 訓練集合 | n | 1-NN transfer | retrieval or fold | RNAfold | random template |
|:--|:--|--:|--:|--:|--:|--:|
| ArchiveII, as released by UFold | RNAStrAlign | 393 | 0.926 | 0.935 | 0.593 | 0.143 |
| ArchiveII, full | RNAStrAlign | 3,966 | 0.911 | 0.920 | 0.577 | 0.141 |
| TS0 (bpRNA-1m) | TR0 | 1,305 | 0.734 | 0.765 | 0.508 | 0.013 |
| TestSetA | TrainSetA | 592 | 0.704 | 0.745 | 0.642 | 0.065 |
| TestSetB | TrainSetA | 430 | 0.500 | 0.560 | 0.540 | 0.016 |
| bpRNA-new | TR0 | 5,401 | 0.035 | 0.603 | 0.617 | 0.013 |
: {tbl-colwidths="[26,14,8,13,13,13,13]"}
