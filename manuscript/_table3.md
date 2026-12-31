Table 3. MXfold2's own comparisons with the baselines inserted. The paired difference is proposed minus baseline over the sequences both scored, bootstrapped over Rfam family clusters. A lead that is lost does not make the original claim false where that claim named its competitors. The best competitor is named in @fig-audit.

| comparison | baseline | proposed | best comp. | baseline | orig. margin | audited margin | paired difference, 95% CI | verdict |
|:--|:--|--:|--:|--:|--:|--:|:--|:--|
| T2 seq-wise, TS0 | 1-NN transfer | 0.575 | 0.597 | 0.735 | -0.022 | -0.160 | -0.160 [-0.193, -0.129] | supported flip |
| T2 seq-wise, TS0 | retrieval or fold | 0.575 | 0.597 | 0.765 | -0.022 | -0.190 | -0.191 [-0.224, -0.158] | supported flip |
| T2 family-wise, bpRNA-new | 1-NN transfer | 0.632 | 0.620 | 0.035 | +0.012 | +0.012 | +0.598 [+0.562, +0.636] | lead retained |
| T2 family-wise, bpRNA-new | retrieval or fold | 0.632 | 0.620 | 0.603 | +0.012 | +0.012 | +0.029 [+0.016, +0.042] | lead retained |
| F3 TestSetA | 1-NN transfer | 0.761 | 0.759 | 0.704 | +0.002 | +0.002 | +0.057 [+0.030, +0.082] | lead retained |
| F3 TestSetA | retrieval or fold | 0.761 | 0.759 | 0.745 | +0.002 | +0.002 | +0.015 [-0.004, +0.035] | lead retained |
| F3 TestSetB | 1-NN transfer | 0.601 | 0.581 | 0.500 | +0.020 | +0.020 | +0.101 [+0.068, +0.134] | lead retained |
| F3 TestSetB | retrieval or fold | 0.601 | 0.581 | 0.560 | +0.020 | +0.020 | +0.041 [+0.023, +0.059] | lead retained |

: {tbl-colwidths="[17,11,8,8,8,8,9,19,12]"}
