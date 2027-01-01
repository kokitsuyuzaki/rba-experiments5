# Superseded: sincFold settings run with rna-llm-folding's training rule

These are the RNAstralign 1-NN runs as they stood at commit d32769a, when the
template pool was `partition != "test"` and therefore included the validation
partition.  sincFold's `train()` fits on `train.csv` alone, so that pool was
wrong for this paper; the corrected runs are in `../rnallm/`.

Kept so the before/after comparison in
`results/tables/sincfold/trainrule_change.tsv` can be recomputed, not because
they are results.  The ArchiveII sequence-wise setting has no file here: it
never had its own run, it reused `ArchiveII_kfold`, which remains correct for
Zablocki et al. and is unchanged.
