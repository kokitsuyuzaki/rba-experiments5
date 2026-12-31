#!/usr/bin/env bash
# Waits for the running Phase 8 batch, then runs the A-15 priority order.
#
# A-15 reordered these by identifiability rather than by the size of the
# effect: E4 is the only non-trivial condition whose control can separate the
# cost of losing relatives from the cost of losing data, so it gets the extra
# training seeds, and E6 and E7b get none.  Seeds 2 and 3 are added for E4's
# four arms; the runner reads each finished run's stamp and will not retrain
# anything already done, so re-running it is safe.
set -u
cd "$(dirname "$0")/../.."
source /data/conda/miniforge3/etc/profile.d/conda.sh
conda activate rba5-py
export RBA5_DATA_ROOT=/data/rba5

while pgrep -f "train_mxfold2_variants" > /dev/null; do sleep 120; done
echo "=== $(date -Is) previous batch finished; starting A-15 order ==="

python scripts/ablation/train_mxfold2_variants.py \
  --variants /data/rba5/ablation/TR0_TS0 --test TS0 \
  --test-list /data/rba5/extract/bpRNA/data/TS0-canonicals.lst \
  --outdir /data/rba5/ablation/runs --epochs 3 --jobs 1 --seeds 2 3 \
  --only E4_id70_B E4_id70_C2_rseed1 E4_id70_C2_rseed2 E4_id70_C2_rseed3 \
         E4_id70_C1_rseed1 E0_full

echo "=== $(date -Is) E4 seeds done; E7_clan next ==="
python scripts/ablation/train_mxfold2_variants.py \
  --variants /data/rba5/ablation/TR0_TS0 --test TS0 \
  --test-list /data/rba5/extract/bpRNA/data/TS0-canonicals.lst \
  --outdir /data/rba5/ablation/runs --epochs 3 --jobs 1 --seeds 1 \
  --only E7_clan_B E7_clan_C2_rseed1 E7_clan_C2_rseed2 E7_clan_C2_rseed3 \
         E7_clan_C1_rseed1

echo "=== $(date -Is) done ==="
python scripts/ablation/summarize_removal.py
