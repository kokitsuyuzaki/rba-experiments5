Table 3. Each audited paper's own comparisons with the baselines inserted. The paired difference is proposed minus baseline over the sequences both scored, bootstrapped over Rfam family clusters. A lead that is lost does not make the original claim false where that claim named its competitors. The best competitor is named in @fig-audit. Cluster counts are Rfam families plus unassigned singletons, except on ArchiveII, where they are that benchmark's own nine family labels. UFold's TS0 best competitor, SPOT-RNA at 0.619, is derived from the 5.7% improvement the paper states rather than transcribed, the paper printing no absolute value for it.

| comparison | baseline | proposed | best comp. | baseline | orig. margin | audited margin | paired difference, 95% CI | clusters | verdict |
|:--|:--|--:|--:|--:|--:|--:|:--|--:|:--|
| MXfold2 T2 seq-wise, TS0 | 1-NN transfer | 0.575 | 0.597 | 0.734 | -0.022 | -0.160 | -0.160 [-0.193, -0.129] | 680 | baseline beats proposed not leader supported |
| MXfold2 T2 seq-wise, TS0 | retrieval or fold | 0.575 | 0.597 | 0.765 | -0.022 | -0.190 | -0.191 [-0.224, -0.158] | 680 | baseline beats proposed not leader supported |
| MXfold2 T2 family-wise, bpRNA-new | 1-NN transfer | 0.632 | 0.620 | 0.035 | +0.012 | +0.012 | +0.598 [+0.562, +0.636] | 593 | lead retained |
| MXfold2 T2 family-wise, bpRNA-new | retrieval or fold | 0.632 | 0.620 | 0.603 | +0.012 | +0.012 | +0.029 [+0.016, +0.042] | 593 | lead retained |
| MXfold2 F3 TestSetA | 1-NN transfer | 0.761 | 0.759 | 0.704 | +0.002 | +0.002 | +0.057 [+0.012, +0.107] | 286 | lead retained |
| MXfold2 F3 TestSetA | retrieval or fold | 0.761 | 0.759 | 0.745 | +0.002 | +0.002 | +0.015 [-0.020, +0.043] | 286 | lead retained |
| MXfold2 F3 TestSetB | 1-NN transfer | 0.601 | 0.581 | 0.500 | +0.020 | +0.020 | +0.101 [-0.014, +0.255] | 44 | lead retained |
| MXfold2 F3 TestSetB | retrieval or fold | 0.601 | 0.581 | 0.560 | +0.020 | +0.020 | +0.041 [+0.006, +0.070] | 44 | lead retained |
| UFold F2 ArchiveII (393) | 1-NN transfer | 0.910 | 0.840 | 0.926 | +0.070 | -0.015 | -0.015 [-0.049, +0.016] | 9 | numeric flip unsupported |
| UFold F2 ArchiveII (393) | retrieval or fold | 0.910 | 0.840 | 0.935 | +0.070 | -0.025 | -0.025 [-0.073, +0.007] | 9 | numeric flip unsupported |
| UFold F3 TS0 | 1-NN transfer | 0.654 | 0.619 | 0.734 | +0.035 | -0.081 | -0.081 [-0.109, -0.054] | 680 | supported flip |
| UFold F3 TS0 | retrieval or fold | 0.654 | 0.619 | 0.765 | +0.035 | -0.111 | -0.111 [-0.142, -0.082] | 680 | supported flip |

: {tbl-colwidths="[18,10,7,7,7,7,8,18,6,12]"}
