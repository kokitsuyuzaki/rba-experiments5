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
