#!/usr/bin/env bash
# Round 5's GPU work, in the order it has to happen, on one card.
#
# P3 (the ArchiveII retraining grid) and P4 (the same arms on frozen
# foundation-model embeddings) both want the whole device, and another
# project has held about 23 GiB of it for over a day.  So they run one after
# the other, not together, and each job waits for room before it starts.
# Nothing here stops anyone else's work.
#
# Safe to re-run: every job has a completion marker, and a finished job is
# skipped rather than repeated.
#
#   setsid nohup bash scripts/run_round5_gpu.sh > logs/round5_gpu_chain.log 2>&1 &
set -u

cd "$(dirname "$0")/.."
source /data/conda/miniforge3/etc/profile.d/conda.sh
conda activate rba5-py
export RBA5_DATA_ROOT=/data/rba5

say() { echo "=== $(date -Is) $*"; }

say "P3: the ArchiveII retraining grid"
python -u scripts/gpu_queue.py --jobs queue/p3_archiveii.tsv \
    --concurrency 1 --need-gib 16 --retries 3 --pause 600
say "P3 finished with status $?"

# The contrasts are recomputed here rather than at the end of the round, so
# that an interrupted chain still leaves a consistent set of tables.
say "recomputing the retraining contrasts"
python -u scripts/ablation/archiveii_retrain_contrasts.py || true

say "P4: the same arms on frozen foundation-model embeddings"
# Check the embeddings are all there first.  The official loader substitutes
# a zero matrix for a missing id without saying so, and a run trained on
# absent features is indistinguishable from a weak model.
python -u scripts/audit/check_embeddings.py || true
python -u scripts/gpu_queue.py --jobs queue/p4_archiveii.tsv \
    --concurrency 1 --need-gib 16 --retries 3 --pause 600
say "P4 finished with status $?"

say "recomputing the contrasts across embeddings"
python -u scripts/ablation/archiveii_retrain_contrasts.py || true

say "chain complete"
