#!/usr/bin/env bash
# ArchiveII embeddings for the foundation-model removal experiment (round 5 §6).
#
# Zenodo 13821093, the record the rna-llm-folding README points at.  Only the
# ArchiveII files: the bpRNA ones are 5-11 GB each and nothing in this round
# retrains on bpRNA.  Downloads are sequential, which is slower and kinder to
# the host.
#
# The .h5 files land where train_model.py looks for them,
# data/embeddings/<name>.h5, so the published training script runs unchanged.
set -eu
cd /data/rba5/vendor/rna-llm-folding/data/embeddings
base=https://zenodo.org/records/13821093/files

for f in rnafm_ArchiveII ERNIE-RNA_ArchiveII RiNALMo_ArchiveII; do
    if [ -f "$f.h5" ]; then
        echo "=== $(date -Is) $f.h5 already here, skipping"
        continue
    fi
    echo "=== $(date -Is) fetching $f.7z"
    curl -L --fail --retry 3 --retry-delay 30 -C - -o "$f.7z" "$base/$f.7z?download=1"
    echo "=== $(date -Is) extracting $f.7z"
    python -c "
import py7zr, sys
with py7zr.SevenZipFile(sys.argv[1], 'r') as z:
    z.extractall('.')
" "$f.7z"
    rm -f "$f.7z"
    echo "=== $(date -Is) $f done"
done
echo "=== $(date -Is) all embeddings present"
ls -l *.h5
