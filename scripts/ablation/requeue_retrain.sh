#!/usr/bin/env bash
# Re-run the ArchiveII one-hot retraining runs that died of GPU contention.
#
# Why this exists
# ---------------
# The machine has one L40S.  Phase 8 (``train_mxfold2_variants.py``) and the
# round-4 retraining (``archiveii_retrain.py``) both want it, and nothing
# arbitrates between them: when Phase 8 moved on to the E3_id80 variants the
# retraining's next run found no free device memory and died.  PyTorch then
# asserted inside NVML while trying to *report* the out-of-memory, so the log
# shows an NVML failure rather than an OOM -- the NVML mismatch that
# ``nvidia-smi`` complains about is real but is a symptom here, not the cause.
#
# Why it no longer waits for Phase 8
# ----------------------------------
# The first version of this script waited for the MXfold2 batch to end before
# starting.  That was the wrong read of the queue: ``run_next_batch.sh`` starts
# a fresh batch as soon as the previous one finishes, and the batch now running
# is E4 at two extra seeds over six variants, at 30-140 minutes a run.  Waiting
# politely behind it meant waiting about a day for seven runs of under an hour.
#
# Coexisting is what actually happened for most of the grid: arms D and E at
# training seeds 2 and 3 trained to completion *while* Phase 8 was running.
# The one-hot model is small; only the heavy E3_id80 variant crowded it out.
# So this retries instead of waiting, which costs a wasted run when it loses
# the race and nothing when it does not.
#
# ``archiveii_retrain.py`` reuses any run whose marker is already on disk, so
# each pass attempts only what is still missing.  It deliberately does not stop
# anything: Phase 8 is this project's own batch and the rest of the load on the
# box belongs to another project.
set -u
cd /home/ubuntu/rba-experiments5
source /data/conda/miniforge3/etc/profile.d/conda.sh
conda activate rba5-py
export RBA5_DATA_ROOT=/data/rba5

log=logs/archiveii_retrain.log

for pass in 1 2 3 4; do
    echo "=== $(date -Is) requeue pass $pass: retrying whatever is missing ===" >>"$log"
    python scripts/ablation/archiveii_retrain.py \
        --folds 0 --arms A B C D E --train-seeds 1 2 3 >>"$log" 2>&1

    # Missing runs are the ones with no mean F1 in the results table.
    missing=$(python - <<'PY'
import csv, pathlib
rows = list(csv.DictReader(
    pathlib.Path("results/tables/ablation/archiveii_onehot_retrain.tsv").open(),
    delimiter="\t"))
done = {(r["arm"], r["training_seed"]) for r in rows
        if r["fold"] == "0" and r["mean_f1"]}
print(len([1 for arm in "ABCDE" for s in "123" if (arm, s) not in done]))
PY
)
    echo "=== $(date -Is) requeue pass $pass: $missing of 15 runs still missing ===" >>"$log"
    [ "$missing" = "0" ] && break
    sleep 900
done
echo "=== $(date -Is) requeue: finished ===" >>"$log"
