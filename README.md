# rba-experiments5 — RBA5

A retrospective benchmark audit (RBA) of generalization claims in RNA secondary
structure prediction.

Published benchmarks are reconstructed as their authors ran them — same
training set, same test set, same scoring code — and one missing comparator is
inserted: **1-NN structure transfer**, which takes the single training RNA whose
sequence is most similar to the test RNA, aligns the two, and copies the
template's known base pairs across. No energy model, no learning, no structure
of the test RNA.

The question is not which method is best on a fresh dataset. It is how much of
each paper's reported advantage survives once the benchmark contains the
cheapest thing a benchmark ought to contain.

## Where it stands

Seven papers investigated; the baseline could be inserted under the original
conditions in five of them, over ten evaluation tables. It is not ten papers,
and the comparison conditions were not loosened to make it ten — every table
that could not be entered is in `docs/blockers.md` with the reason.

The results point both ways, and both are reported.

- On **bpRNA TS0** the baseline reaches 0.734 and passes every method in
  sincFold's, UFold's and BPfold's tables. Against sincFold, the one table
  where per-sequence values were published and a paired test is possible, the
  margin is +0.103 [+0.076, +0.132] over 586 family clusters.
- On **bpRNA-new**, the cross-family set, the same baseline collapses to 0.035
  and every method in TrioFold's table is far above it. BPfold keeps its
  ArchiveII lead too. A trained model does something a copy cannot.
- **Copying a random relative** scores 0.637 on the TS0 RNAs that have one,
  beating RNAfold and tying MXfold2 — so much of the score is family
  membership rather than retrieval. Picking the *nearest* relative adds
  +0.171 [+0.137, +0.202] where there is a choice to make.
- About **a quarter** of the baseline's correct pairs can be traced to a single
  Rfam consensus column shared by template and test RNA. That figure errs in
  both directions and is not a bound either way.

Two scripts check the work rather than produce it:
`scripts/audit/check_manuscript_numbers.py` ties every figure in the
manuscripts to the file it came from and holds the English and Japanese
together, and `scripts/ablation/verify_removal_arms.py` confirms the ablation's
arms differ as their definitions say, without importing the code that built
them.

- `docs/analysis_plan.md` — conditions, scoring rules, claim-audit decision
  rules and primary endpoints, fixed before the results
- `docs/novelty_assessment.md` — what the existing critiques already did
- `docs/audits/<ID>/` — one audited paper: claims quoted from its full text,
  the original comparison table, the audited table
- `src/rba5/` — formats, scoring (house rules and bit-exact replicas of the
  authors' own scorers), similarity, structure transfer, folding
- `results/` — neighbour tables, per-sequence predictions, aggregates, figures
- `tests/` — format, coordinate, scoring and transfer checks, including a
  cross-check against the audited papers' released scoring code

Large data stay outside the repository, under `RBA5_DATA_ROOT` (default
`/data/rba5`); see `docs/data_dictionary.md`.
