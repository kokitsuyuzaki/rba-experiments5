#!/usr/bin/env python
"""Round 4 §3-4: remove the duplicates from training and retrain.

Why this exists beside the strata
---------------------------------
``scripts/audit/rnallm_strata.py`` rescores *fixed* predictions on subsets of
the test set.  That answers "how much of the published score was earned on
test RNAs that had a close relative to lean on".  It cannot answer "what
would the model have scored had it never seen one", because a model trained
with relatives keeps whatever it learned from them however the test set is
later filtered.

This script answers the second question the only way it can be answered: by
changing the training set and training again, with the test set held fixed.

Arms, all with the same fixed test partition
--------------------------------------------
``A``   the published training set for the fold
``B``   remove every training RNA whose sequence occurs in the test set
``C``   remove the same number uniformly at random
``D``   remove every training RNA above an identity threshold to any test RNA
``E``   remove the same number as B, matched on length and GC content

Estimands, kept apart as in ``docs/analysis_plan.md`` §10:
total drop ``A-B``; data-size effect ``A-C``; duplicate-specific effect
``C-B`` and, against the matched control, ``E-B``.

Identifiability
---------------
Amendment A-15 records what went wrong in Phase 8: once the removal set is a
large share of the training data, a same-sized random control removes most of
the relatives too, and the contrast stops estimating what it is supposed to.
The share is printed and recorded before any model is trained, and a run
whose removal share is at or above 50% is marked unidentified rather than
decomposed.  Here B removes roughly 5% of the fold, which is comfortably in
the identifiable range -- but the check runs anyway, because the point of a
check is that it runs when you expect it to pass.

Seeds: the removal seed and the training seed are separate, and the
combinations are not treated as independent replicates.

Usage::

    python scripts/ablation/archiveii_retrain.py --folds 0 --arms A B C D E
"""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from rba5 import removal, rnallm  # noqa: E402

REPO = rnallm.repo_root()
WORK = Path(os.environ.get("RBA5_DATA_ROOT", "/data/rba5")) / "ablation" / "archiveii_onehot"
OUT = ROOT / "results" / "tables" / "ablation"

#: Arm D's threshold, and the two further thresholds round 5 adds.  At 0.80
#: the corrected rule removes 56% of the fold, which amendment A-15 puts past
#: the point where a same-sized control can isolate the cost of losing
#: relatives; 0.90 removes 39% and is the identifiable threshold arm.
IDENTITY_THRESHOLD = 0.80
THRESHOLDS = {"D": 0.80, "D90": 0.90, "D70": 0.70}

#: The training subprocess needs torch and h5py, which live in ``rba5-ufold``;
#: this orchestrator needs ViennaRNA, which lives in ``rba5-py``.  No single
#: environment has all three, so the interpreter for the child is named
#: explicitly rather than inherited.
TRAIN_PYTHON = os.environ.get(
    "RBA5_TORCH_PYTHON", "/data/conda/envs/rba5-ufold/bin/python")


def gc(seq: str) -> float:
    return (seq.count("G") + seq.count("C")) / len(seq) if seq else 0.0


def load_max_identity(fold: int) -> dict[str, float]:
    """Each training RNA's maximum identity to the fold's test set.

    Computed once by ``scripts/ablation/train_max_identity.py``; this only
    reads it, and fails loudly rather than falling back to the 1-NN table,
    which is the shortcut amendment A-20 exists to remove.
    """
    path = (ROOT / "results" / "tables" / "neighbours"
            / f"train_max_identity_ArchiveII_kfold_{fold}.tsv.gz")
    if not path.exists():
        raise SystemExit(
            f"missing {path.relative_to(ROOT)}.  Run\n"
            f"    python scripts/ablation/train_max_identity.py "
            f"--setting ArchiveII_kfold")
    df = pd.read_csv(path, sep="\t")
    return dict(zip(df.train_id, df.max_identity))


def matched_control(ref: pd.DataFrame, train: pd.DataFrame,
                    exclude: set[str], target: list[str]) -> list[str]:
    """Same size as ``target``, matched on length and GC, chosen without
    regard to relatedness.

    Greedy nearest match on ``|dL|/L + |dGC|``, each candidate used once.
    Shared by arm E and by the threshold arms' G controls so that "matched"
    means one thing in this file.
    """
    want = [(len(ref.sequence.loc[i]), gc(ref.sequence.loc[i])) for i in target]
    cand = [(i, len(s), gc(s)) for i, s in zip(train.index, train.sequence)
            if i not in exclude]
    out: list[str] = []
    taken: set[str] = set()
    for L, g in want:
        best = None
        for i, cl, cg in cand:
            if i in taken:
                continue
            cost = abs(cl - L) / max(L, 1) + abs(cg - g)
            if best is None or cost < best[0]:
                best = (cost, i)
        if best:
            taken.add(best[1])
            out.append(best[1])
    return out


def removal_sets(fold: int, rseed: int) -> dict[str, list[str]]:
    """Which training ids each arm drops, for one fold."""
    ref = rnallm.load_sequences("ArchiveII")
    test_ids, train_ids = rnallm.split_ids("ArchiveII_kfold", fold)
    test_seqs = set(ref.loc[test_ids].sequence)

    train = ref.loc[train_ids]
    # B: every training RNA whose sequence is also a test sequence.
    b = [i for i, s in zip(train.index, train.sequence) if s in test_seqs]

    rng = random.Random(1000 * rseed + fold)
    # C: the same count, uniformly at random from the rest of the fold.
    pool = [i for i in train_ids if i not in set(b)]
    c = rng.sample(pool, min(len(b), len(pool)))

    # D: every training RNA whose maximum identity to *any* test RNA reaches
    # the threshold.  Amendment A-20: this is a property of the training RNA,
    # so it is read from the reverse search (training queried against test),
    # not from the 1-NN table, which holds one winner per test RNA and
    # therefore keeps every relative that lost a tie-break.
    ident = load_max_identity(fold)
    d = {arm: removal.remove_above(ident, thr) for arm, thr in THRESHOLDS.items()}

    # E: the same count as B, matched on length and GC to the B set.
    e = matched_control(ref, train, set(b), b)

    sets = {"A": [], "B": b, "C": c, "E": e}
    sets.update(d)
    # F and G are the controls for the threshold arms: the same count as the
    # arm they control, drawn without regard to relatedness.  B's controls
    # are C (uniform) and E (matched); D90's are F90 and G90, and so on.
    #
    # The controls for the threshold arms are drawn from the *whole* training
    # set, and so may remove some of the same RNAs the arm removes.  They
    # have to be: at 0.80 the arm takes 1,726 of 3,091, and only 1,365 are
    # left, so a control that avoided the arm could not match its size and
    # would stop being a control for size --- the one thing it is for.  What
    # the overlap costs is not hidden: ``verify_removal_arms.py`` reports the
    # share of the arm's removals that each control reproduces, and A-15
    # marks the contrast unidentified when the arm is half the training set.
    #
    # B's controls keep the exclusion, because at 7.7% it is affordable: C
    # and E can be the same size as B while removing no duplicate at all,
    # which isolates the data-size term more cleanly than an overlapping
    # control would.  Exclude where you can, measure where you cannot.
    for arm in THRESHOLDS:
        n = len(sets[arm])
        suffix = arm[1:]
        sets[f"F{suffix}"] = rng.sample(train_ids, min(n, len(train_ids)))
        sets[f"G{suffix}"] = matched_control(ref, train, set(), sets[arm])
    return sets


def write_partition(path: Path, ref: pd.DataFrame, ids) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ref.loc[list(ids)].to_csv(path)


def run_arm(fold: int, arm: str, drop: list[str], tseed: int, rseed: int,
            epochs: int, dry: bool, emb: str = "one-hot_ArchiveII") -> dict:
    ref = rnallm.load_sequences("ArchiveII")
    test_ids, train_ids = rnallm.split_ids("ArchiveII_kfold", fold)
    keep = [i for i in train_ids if i not in set(drop)]
    share = len(drop) / len(train_ids)

    # The embedding is part of the run's identity: the same arm trained on
    # RNA-FM features is a different run from the same arm on one-hot, and
    # must not reuse its marker.  one-hot keeps the unsuffixed name so the
    # round 4 runs stay valid.
    suffix = "" if emb == "one-hot_ArchiveII" else "_" + emb.replace("_ArchiveII", "")
    tag = f"fold{fold}_{arm}_rseed{rseed}_tseed{tseed}{suffix}"
    wd = WORK / tag
    wd.mkdir(parents=True, exist_ok=True)
    write_partition(wd / "train.csv", ref, keep)
    write_partition(wd / "test.csv", ref, test_ids)

    meta = {
        "fold": fold, "arm": arm, "removal_seed": rseed, "training_seed": tseed,
        "n_train_full": len(train_ids), "n_removed": len(drop),
        "removed_share": round(share, 6), "n_train_used": len(keep),
        "n_test": len(test_ids), "epochs": epochs,
        "identified": share < 0.50,
        "embedding": emb,
        "identity_threshold": THRESHOLDS.get(arm, ""),
    }
    (wd / "run.json").write_text(json.dumps(meta, indent=2))
    if dry:
        return meta

    done = wd / "preds_test.csv"
    if done.exists():
        print(f"  {tag}: already trained, reusing")
    else:
        t0 = time.time()
        # Cap the thread pools.  Left alone, torch takes every core for its
        # CPU operators and this one process reaches ~900% while another
        # project is using the same machine; the run is GPU-bound anyway, so
        # the cap costs little and leaves the box usable.
        env = dict(
            os.environ,
            PYTHONHASHSEED=str(tseed), RBA5_TRAIN_SEED=str(tseed),
            OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
            OPENBLAS_NUM_THREADS="4", NUMEXPR_NUM_THREADS="4",
        )
        for script, extra in (("train_model.py", ["--max_epochs", str(epochs)]),
                              ("test_model.py", [])):
            cmd = [TRAIN_PYTHON, f"src/{script}", "--emb", emb,
                   f"--{'train' if 'train' in script else 'test'}_partition_path",
                   str(wd / ("train.csv" if "train" in script else "test.csv")),
                   "--out_path", str(wd)] + extra
            r = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True)
            if r.returncode != 0:
                meta["error"] = r.stderr[-600:]
                print(f"  {tag}: {script} FAILED\n{r.stderr[-600:]}")
                return meta
        meta["minutes"] = round((time.time() - t0) / 60, 2)

    # Score with the same rule the audit uses everywhere.
    preds = pd.read_csv(done).set_index("id")
    f1s = []
    for rid in test_ids:
        if rid not in preds.index:
            continue
        _r, _p, f1 = rnallm.f1_strict(
            rnallm.as_pairs(ref.base_pairs.loc[rid]),
            rnallm.as_pairs(preds.base_pairs.loc[rid]),
        )
        f1s.append(f1)
    meta["n_scored"] = len(f1s)
    meta["mean_f1"] = round(sum(f1s) / len(f1s), 9) if f1s else ""
    return meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="*", default=[0])
    ap.add_argument("--arms", nargs="*", default=["A", "B", "C", "D", "E"])
    ap.add_argument("--train-seeds", type=int, nargs="*", default=[1])
    ap.add_argument("--removal-seed", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--emb", default="one-hot_ArchiveII",
                    help="embedding name as rna-llm-folding knows it, e.g. "
                         "rnafm_ArchiveII.  The foundation-model weights are "
                         "frozen: these are precomputed features, and only "
                         "the downstream model is retrained (§6).")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    rows = []
    for fold in args.folds:
        drops = removal_sets(fold, args.removal_seed)
        _test, train_ids = rnallm.split_ids("ArchiveII_kfold", fold)
        print(f"\n=== fold {fold}: {len(train_ids)} training RNAs ===")
        for arm in args.arms:
            share = len(drops[arm]) / len(train_ids)
            flag = "" if share < 0.50 else "   <-- NOT IDENTIFIED, do not decompose"
            print(f"  arm {arm}: removes {len(drops[arm]):5d} ({share:.1%}){flag}")
        for arm in args.arms:
            for tseed in args.train_seeds:
                print(f"\n-- fold {fold} arm {arm} train seed {tseed}", flush=True)
                rows.append(run_arm(fold, arm, drops[arm], tseed,
                                    args.removal_seed, args.epochs, args.dry_run,
                                    emb=args.emb))
                if rows[-1].get("mean_f1") != "":
                    print(f"   mean F1 = {rows[-1].get('mean_f1')}")

    df = pd.DataFrame(rows)
    path = OUT / "archiveii_onehot_retrain.tsv"
    if path.exists() and not args.dry_run:
        old = pd.read_csv(path, sep="\t")
        key = ["fold", "arm", "removal_seed", "training_seed"]
        df = pd.concat([old.merge(df[key], on=key, how="left", indicator=True)
                        .query('_merge=="left_only"').drop(columns="_merge"), df],
                       ignore_index=True)
    df.to_csv(path, sep="\t", index=False)
    print(f"\nwrote {path}")
    print(df.to_string(index=False))

    # A run whose training failed must make the process fail.  It used to
    # return 0 regardless, which let the round 5 queue record 48 jobs as done
    # after the GPU stopped accepting work: every one of them had written a
    # row whose mean_f1 was empty and whose error column held a CUDA
    # traceback, and nothing noticed.  The queue retries on a non-zero exit,
    # so this is what makes the retry happen.
    failed = [r for r in rows if r.get("error")]
    if failed:
        print(f"\n{len(failed)} of {len(rows)} runs failed:")
        for r in failed:
            print(f"  fold {r['fold']} arm {r['arm']} "
                  f"tseed {r['training_seed']}: {str(r['error'])[-200:]}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
