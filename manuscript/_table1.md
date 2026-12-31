Table 1. What a copy of one training RNA achieves, scored with each benchmark's own code. 1-NN transfer is the pre-declared primary baseline; random template is a negative control. F here is each paper's own averaging rule, under which an empty prediction scores 0; Table 2's median transfer F uses exact-match F1 with undefined values dropped, so the two are not comparable cell for cell.

| test set | training set | n | 1-NN transfer | retrieval or fold | RNAfold | random template |
|:--|:--|--:|--:|--:|--:|--:|
| ArchiveII, as released by UFold | RNAStrAlign | 393 | 0.926 | 0.935 | 0.593 | 0.143 |
| ArchiveII, full | RNAStrAlign | 3,966 | 0.911 | 0.920 | 0.577 | 0.141 |
| TS0 (bpRNA-1m) | TR0 | 1,305 | 0.734 | 0.765 | 0.508 | 0.013 |
| TestSetA | TrainSetA | 592 | 0.704 | 0.745 | 0.642 | 0.065 |
| TestSetB | TrainSetA | 430 | 0.500 | 0.560 | 0.540 | 0.016 |
| bpRNA-new | TR0 | 5,401 | 0.035 | 0.603 | 0.617 | 0.013 |

: {tbl-colwidths="[26,14,8,13,13,13,13]"}
