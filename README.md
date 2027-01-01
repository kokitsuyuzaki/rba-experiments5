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

Eight papers audited quantitatively, over thirteen evaluation settings on ten
distinct test sets drawn from five source collections. It is not the ten papers
the round asked for, and the comparison conditions were not loosened to make it
ten — every table that could not be entered is in `docs/blockers.md` with the
reason and the measured anchor that rejected it.

The results point both ways, and both are reported.

- **Some published benchmarks can be solved by lookup.** Under ArchiveII's
  random 5-fold split, 692 of 3,864 test RNAs (17.9%) have a byte-identical
  sequence in their own training set and 664 (17.2%) share the reference
  structure too. A verbatim-lookup baseline with no model, no energy function
  and no alignment scores **0.991** there. Under the leave-one-family-out split
  of the same 3,864 RNAs both counts are 0.
- The largest share is on **experimental structures**: 46 of the 116 RNAs in
  BPfold's PDB test set (39.7%) occur verbatim in its training set.
- **Benchmarks are not independent of each other.** bpRNA-new shares 76% of its
  sequences with Rfam 12.3–14.10; the two ArchiveII builds are nested.
- 1-NN structure transfer leads all nineteen published method columns on
  ArchiveII's random split (0.925) and on bpRNA TS0 (0.747 against 0.628).
- **It loses badly where it should.** On the same 3,864 RNAs under a family
  split it falls to 0.025 while ERNIE-RNA holds 0.722; it is the most
  split-sensitive method in the comparison and the strongest language models
  are the most robust. On both PDB-derived benchmarks the deep models lead.
- Excluding TS0, and then excluding duplicate test sets, the baseline's wins
  collapse from four settings to one. That is a weaker result than the previous
  round's, and it is stated as one.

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
