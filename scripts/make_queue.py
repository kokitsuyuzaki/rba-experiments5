#!/usr/bin/env python
"""Write the GPU queue files for round 5.

Separate from ``gpu_queue.py`` so that what is to be run is a file you can
read and diff, not an argument you have to reconstruct.

The budget, and why it is spent this way
----------------------------------------
One L40S and roughly fifteen minutes a run.  The full grid asked for in §5
--- seven arms, two more thresholds, five folds, three seeds --- is about
150 runs, or a day and a half at concurrency two.  So the seeds are spent
where they answer something:

* fold 0 carries three training seeds on every arm, because that is where
  seed-to-seed variation is measured, and the round 4 runs of A, B, C and E
  at three seeds are reused rather than repeated;
* folds 1 to 4 carry one seed on every arm, because across five folds the
  fold-to-fold variation is what they are there to measure;
* the 0.70 threshold runs on fold 0 only: the corrected rule removes 75% of
  the training set there, which A-15 already marks unidentified, so it is
  documentation of the trend rather than an estimand.

Usage::

    python scripts/make_queue.py --target p3
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / "queue"

PY = "/data/conda/envs/rba5-py/bin/python"
ENV = ("RBA5_DATA_ROOT=/data/rba5 "
       "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True")

#: fold -> {arm: [training seeds]}
P3_PLAN: dict[int, dict[str, list[int]]] = {
    0: {
        # A, B, C and E at seeds 1-3 are already on disk from round 4 and are
        # not re-run; arm D's old results are void under A-20 and its name is
        # reused with the corrected rule.
        "D90": [1, 2, 3], "F90": [1, 2, 3], "G90": [1, 2, 3],
        "D": [1, 2, 3], "F": [1, 2, 3], "G": [1, 2, 3],
        "D70": [1], "F70": [1], "G70": [1],
    },
}
for _fold in (1, 2, 3, 4):
    P3_PLAN[_fold] = {a: [1] for a in
                      ("A", "B", "C", "E", "D90", "F90", "G90")}


#: §6.  The foundation-model weights are frozen throughout: these are the
#: embeddings Zablocki et al. published, and only the downstream model is
#: retrained, on the same architecture and the same budget as the one-hot
#: runs.  Exposure of the pretraining corpus to these RNAs is not removed by
#: any of this and is not claimed to be.
#:
#: one-hot is not repeated here --- the P3 queue is the one-hot arm of this
#: same experiment, trained from the same partitions with the same seeds, so
#: its runs are the comparison rather than a duplicate of it.
P4_EMBEDDINGS = ["rnafm", "ERNIE-RNA", "RiNALMo"]
P4_ARMS = ["A", "B", "C", "D90", "F90"]


def p4_jobs() -> list[dict]:
    """One fold, five arms, one seed, per foundation model.

    Fold 0 first and alone: 15 runs is already a day's GPU at the measured
    rate, and the question asked in §6 --- whether the drop under duplicate
    removal is peculiar to one-hot --- is answerable on one fold.  The other
    folds are queued after these land, not before.
    """
    jobs = []
    for emb in P4_EMBEDDINGS:
        for arm in P4_ARMS:
            jid = f"p4_{emb}_fold0_{arm}_tseed1"
            cmd = (f"{ENV} {PY} scripts/ablation/archiveii_retrain.py "
                   f"--folds 0 --arms {arm} --train-seeds 1 "
                   f"--emb {emb}_ArchiveII")
            jobs.append({"job_id": jid, "command": cmd, "fold": 0, "arm": arm,
                         "train_seed": 1,
                         "kind": f"archiveii_{emb}_retrain"})
    return jobs


def p3_jobs() -> list[dict]:
    jobs = []
    for fold in sorted(P3_PLAN):
        for arm, seeds in P3_PLAN[fold].items():
            for seed in seeds:
                jid = f"p3_fold{fold}_{arm}_tseed{seed}"
                cmd = (f"{ENV} {PY} scripts/ablation/archiveii_retrain.py "
                       f"--folds {fold} --arms {arm} --train-seeds {seed}")
                jobs.append({"job_id": jid, "command": cmd,
                             "fold": fold, "arm": arm, "train_seed": seed,
                             "kind": "archiveii_onehot_retrain"})
    return jobs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="p3", choices=["p3", "p4"])
    args = ap.parse_args()

    jobs = {"p3": p3_jobs, "p4": p4_jobs}[args.target]()
    QUEUE.mkdir(parents=True, exist_ok=True)
    path = QUEUE / f"{args.target}_archiveii.tsv"
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(jobs[0]), delimiter="\t")
        w.writeheader()
        w.writerows(jobs)
    print(f"wrote {path.relative_to(ROOT)}: {len(jobs)} jobs")
    by_fold: dict[int, int] = {}
    for j in jobs:
        by_fold[j["fold"]] = by_fold.get(j["fold"], 0) + 1
    print("  per fold: " + ", ".join(f"{k}={v}" for k, v in sorted(by_fold.items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
