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
# So this waits for the GPU to be free rather than competing for it.
# ``archiveii_retrain.py`` reuses any run whose marker is already on disk, so
# re-running the full grid repeats only what failed.
#
# It deliberately does not stop anything: Phase 8 is this project's own
# long-running batch and the other load on the box belongs to another project.
set -u
cd /home/ubuntu/rba-experiments5
source /data/conda/miniforge3/etc/profile.d/conda.sh
conda activate rba5-py
export RBA5_DATA_ROOT=/data/rba5

log=logs/archiveii_retrain.log
echo "=== $(date -Is) requeue: waiting for the GPU to come free ===" >>"$log"

# Wait for the Phase 8 orchestrator, any mxfold2 training it launched, and the
# first retraining orchestrator, which is still working through the grid and
# would otherwise be handed the same run twice.
while pgrep -f "train_mxfold2_variants.py" >/dev/null \
   || pgrep -f "bin/mxfold2 train" >/dev/null \
   || pgrep -f "archiveii_retrain.py" >/dev/null; do
    sleep 300
done

echo "=== $(date -Is) requeue: GPU free, resuming the retraining grid ===" >>"$log"
python scripts/ablation/archiveii_retrain.py \
    --folds 0 --arms A B C D E --train-seeds 1 2 3 >>"$log" 2>&1
echo "=== $(date -Is) requeue: finished ===" >>"$log"
