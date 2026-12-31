Table 2. What each test set shares with the training set it is evaluated against. Sharing a sequence is a property of the benchmark, not a verdict on any method; only the third column, where the reference structure is present too, is direct label exposure. The last column is a median of exact-match F1 over sequences with at least one reference pair, which is not the averaging rule of Table 1.

| test set and training set | n | verbatim | + same structure | median identity | ≥ 0.95 | median transfer F |
|:--|--:|--:|--:|--:|--:|--:|
| ArchiveII as released by UFold (393) | 393 | 203 (51.7%) | 170 (43.3%) | 1.000 | 264 | 1.000 |
| ArchiveII, full (3966) | 3,966 | 1869 (47.1%) | 1607 (40.5%) | 0.992 | 2522 | 1.000 |
| TS0 from TR0 | 1,305 | 0 (0.0%) | 0 (0.0%) | 0.702 | 0 | 0.874 |
| TestSetA from TrainSetA | 592 | 5 (0.8%) | 5 (0.8%) | 0.674 | 7 | 0.800 |
| TestSetB from TrainSetA | 430 | 0 (0.0%) | 0 (0.0%) | 0.550 | 0 | 0.706 |
| bpRNA-new from TR0 | 5,401 | 0 (0.0%) | 0 (0.0%) | 0.522 | 0 | 0.200 |

: {tbl-colwidths="[30,8,13,14,12,8,15]"}
