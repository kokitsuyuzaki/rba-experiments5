Table 4. UFold's ArchiveII subset split by whether the test sequence occurs in the training split, scored under UFold's own rule. Intervals are bootstrapped over ArchiveII's own family labels, of which the three strata hold six, three and nine, so they are wide by construction. The retrieval pool is the RNAStrAlign distribution released with MXfold2, not UFold's own unreleased split.

| exposure | n | families | UFold | 1-NN transfer | retrieval or fold | RNAfold | UFold - transfer, 95% CI |
|:--|--:|--:|--:|--:|--:|--:|:--|
| same sequence and structure | 170 | 6 | 0.939 | 1.000 | 1.000 | 0.555 | -0.061 [-0.120, -0.021] |
| same sequence only | 33 | 3 | 0.902 | 0.953 | 0.953 | 0.599 | -0.051 [-0.098, +0.000] |
| not in training | 190 | 9 | 0.887 | 0.854 | 0.874 | 0.626 | +0.032 [-0.012, +0.079] |
: {tbl-colwidths="[21,5,7,8,11,13,8,22]"}
