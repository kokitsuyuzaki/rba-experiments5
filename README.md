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

Nine papers audited quantitatively --- one by running its released weights,
six by rescoring released per-sequence predictions, two against published
aggregates. A tenth, structRFM, has its condition rebuilt (its TS0 is the
audited TS0 by identifier, not merely by count) but no comparison yet, so it
is not counted among the nine. It is still short of the ten the round asked
for, and the conditions were not loosened to reach ten: every table that
could not be entered is in `docs/blockers.md` with the reason and the
measured anchor that rejected it.

Round 5 added three papers and corrected three of our own errors. TU-Fold
(Tier B, its own weights run here) beats the baseline on every setting of
RNA8F, and RNA8F has no exact train-test duplicate at all. RiNALMo's nine
held-out-family checkpoints sit on splits where the baseline scores 0.043
and the verbatim lookup never answers once. Szikszai et al. 2022 turns out
to own the splits this project has been using: on their k-fold the baseline
scores 0.927 against their model's 0.72, and on their family-fold 0.025
against 0.50 --- the same baseline, the same RNAs, landing on both sides of
their own thesis and supporting it.

The correction that cost us a result is recorded in both manuscripts: with
the template pool fixed to sincFold's actual training partition, our
reversal over sincFold on ArchiveII's sequence-wise split no longer excludes
zero.

The results point both ways, and both are reported.

- **Some published benchmarks can be solved by lookup.** Under ArchiveII's
  random 5-fold split, 692 of 3,864 test RNAs (17.9%) have a byte-identical
  sequence in their own training set and 664 (17.2%) share the reference
  structure too. A verbatim-lookup baseline with no model, no energy function
  and no alignment scores **0.991** there. Under the leave-one-family-out split
  of the same 3,864 RNAs both counts are 0.
- The largest share is on **RNAStrAlign**, the benchmark where everything
  scores near the ceiling: 6,951 of its 22,611 test RNAs (30.7%) have a
  byte-identical training sequence and 84.6% sit at or above 90% identity. A
  lookup answers for that 30.7% at **0.999**, 6,914 of 6,951 answers exact.
  sincFold reports 0.986 there and the baseline reaches 0.982 — which we read
  not as a baseline matching a deep model but as a benchmark on which neither
  result separates from copying.
- Among **experimental structures**: 46 of the 116 RNAs in BPfold's PDB test
  set (39.7%) occur verbatim in its training set.
- **Benchmarks are not independent of each other.** bpRNA-new shares 76% of its
  sequences with Rfam 12.3–14.10; the two ArchiveII builds are nested.
- 1-NN structure transfer leads all nineteen published method columns on
  ArchiveII's random split (0.925) and on bpRNA TS0 (0.747 against 0.628).
- **It loses badly where it should.** On the same 3,864 RNAs under a family
  split it falls to 0.025 while ERNIE-RNA holds 0.722; it is the most
  split-sensitive method in the comparison and the strongest language models
  are the most robust. On both PDB-derived benchmarks the deep models lead.
- Across the thirteen settings the baseline reverses the published leader in
  five and the reversal is statistically supported in four. Excluding TS0 that
  falls to two; excluding duplicate test sets, three. All three papers are
  beaten on at least one of their own settings and **none on all of them**.
- **Which one wins is set by the benchmark, not by the method.** Binning test
  RNAs by maximum identity to their own training set, the baseline's curve is
  the steeper one everywhere and the two cross: near 70% identity on ArchiveII,
  near 60% on bpRNA TS0 and PDB-RNA. 2,398 of ArchiveII's 3,864 test RNAs sit
  above 90%, and 3,863 of them have a same-Rfam-family RNA in training — one
  RNA in the benchmark is evaluated without a same-family relative.
- **Retraining separates the two explanations.** Removing the 239 duplicated
  training RNAs from ArchiveII's fold 0 costs the one-hot model 0.027 F1
  [0.015, 0.034]; removing 239 at random costs nothing measurable (−0.001,
  interval spanning zero), so the drop is not a data-size effect. In the
  MXfold2 series the answer goes the other way: across the four identified
  conditions the relative-specific term is 0.003–0.006 against a data-size
  term of 0.014–0.041, and a condition that removes six RNAs of 10,814 still
  moves 0.006, which is the noise floor those estimates sit under. Removing
  exact duplicates and removing relatives are different operations with
  different answers.
- **Identity is not the whole story, and this is the part a threshold misses.**
  On bpRNA-new the baseline is flat at 0.01–0.04 including the 4,523 RNAs at
  50–60% identity, where the same band on TS0 gives 0.374. bpRNA-new excludes
  the test families, so its nearest training sequences are alignment matches
  rather than relatives. No test RNA there reaches 70% identity while 93.9%
  share a clan.

Four scripts check the work rather than produce it:
`scripts/audit/check_manuscript_numbers.py` ties all 96 figures in the
manuscripts to the files they came from and holds the English and Japanese
together; `scripts/audit/verify_overlap_counts.py` recounts the train-test
overlap from the raw splits without importing the ladder that produced it;
and `scripts/ablation/verify_removal_arms.py` confirms the ablation's arms
differ as their definitions say, without importing the code that built them.
And `scripts/figures/check_figure_colours.py` measures every pair of
colours that share a figure, in OKLab and under three simulated colour-vision
deficiencies, because a figure that fails this renders perfectly and looks
fine. It found five pairs below the floor, including a violet and a blue
separated by 1.6 under deuteranopia while carrying "model" against "retrieval
or fold".

Two of these found real defects on their first run, one of them in the
verification itself — which is the point of writing a check by a route
different from the thing it checks.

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
