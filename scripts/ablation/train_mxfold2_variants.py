#!/usr/bin/env python3
"""Retrain MXfold2 on each training-set variant and score it on the fixed test set.

Every condition gets the identical architecture, optimiser, learning rate and
epoch count, taken from the configuration the authors shipped with the
evaluation weights; only the list of training RNAs changes.  The budget is
stated rather than tuned, so the absolute numbers sit below the published ones
and only the differences between arms are interpreted.

MXfold2's training is CPU-bound with a small GPU kernel, so several runs share
one GPU; ``--jobs`` sets how many.

This script only *schedules* runs and collects results; it refuses to start a
condition whose variant list was not built (see
``scripts/ablation/build_training_variants.py``), so a condition that was
dropped for leaving too little training data stays visibly dropped.

Usage:
    python scripts/ablation/train_mxfold2_variants.py \
        --variants /data/rba5/variants/TR0_minus_TS0 \
        --test TS0 --epochs 3 --jobs 6 \
        --outdir /data/rba5/ablation/mxfold2_TS0
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import pathlib
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

DATA_ROOT = pathlib.Path(os.environ.get("RBA5_DATA_ROOT", "/data/rba5"))
# the variant lists and the test list both hold paths relative to this root
DATA_CWD = DATA_ROOT / "extract" / "bpRNA"
MX_ENV = "/data/conda/envs/rba5-mxfold2/bin"

# The architecture of the authors' TR0-canonicals.conf, spelled out so that the
# retrained models differ from the published one only in their training data
# and their epoch budget.
SCRIPT_VERSION = "A-12"  # bump when training or scoring changes meaning
ARCH = (
    "--model MixC --max-helix-length 30 --embed-size 64 "
    + "--num-filters 64 " * 8
    + "--filter-size 5 --filter-size 3 --filter-size 5 --filter-size 3 "
    + "--filter-size 5 --filter-size 3 --filter-size 5 --filter-size 3 "
    + "--pool-size 1 --dilation 0 --num-lstm-layers 2 --num-lstm-units 32 "
    + "--num-transformer-layers 0 --num-hidden-units 32 "
    + "--num-paired-filters 64 " * 8
    + "--paired-filter-size 5 --paired-filter-size 3 --paired-filter-size 5 --paired-filter-size 3 "
    + "--paired-filter-size 5 --paired-filter-size 3 --paired-filter-size 5 --paired-filter-size 3 "
    + "--dropout-rate 0.5 --fc-dropout-rate 0.5 --num-att 8 --pair-join cat"
)


def parse_variant(stem: str) -> dict:
    """Split a variant list's name into the fields a run is identified by.

        E0_full                -> E0_full,  arm A,  no removal seed
        E4_id70_B              -> E4_id70,  arm B,  no removal seed
        E4_id70_C2_rseed3      -> E4_id70,  arm C2, removal seed 3

    The arm and the removal seed have to come out separately: the old code
    derived the condition with ``stem.replace("_B", "").split("_C_")[0]``,
    which left every C1/C2 name untouched, so the control arms silently
    carried no removal count at all and nothing downstream could tell a
    control from the removal it controls for.
    """
    parts = stem.split("_")
    arm, rseed = "A", None
    if len(parts) >= 2 and parts[-1].startswith("rseed") and parts[-2] in ("C1", "C2"):
        arm, rseed, parts = parts[-2], int(parts[-1][5:]), parts[:-2]
    elif parts[-1] in ("B", "C1", "C2"):
        arm, parts = parts[-1], parts[:-1]
    return {"condition": "_".join(parts), "arm": arm, "removal_seed": rseed}


def run(cmd: str, log: pathlib.Path) -> int:
    with log.open("w") as fh:
        return subprocess.run(shlex.split(cmd), stdout=fh,
                              stderr=subprocess.STDOUT, cwd=DATA_CWD).returncode


def train_key(args, variant: pathlib.Path, seed: int) -> dict:
    """Everything that has to match for a trained model to be reusable."""
    ident = parse_variant(variant.stem)
    return {
        "list_sha256": hashlib.sha256(variant.read_bytes()).hexdigest(),
        "n_train": sum(1 for _ in variant.open()),
        "condition": ident["condition"], "arm": ident["arm"],
        "removal_seed": ident["removal_seed"],
        "train_seed": seed, "epochs": args.epochs, "arch": ARCH,
        "device": f"gpu{args.gpu}" if args.gpu >= 0 else "cpu",
        "builder": SCRIPT_VERSION,
    }


def one_condition(args, variant: pathlib.Path, seed: int, outdir: pathlib.Path) -> dict:
    tag = f"{variant.stem}_seed{seed}"
    work = outdir / tag
    work.mkdir(parents=True, exist_ok=True)
    param = work / "model.pth"
    result = work / f"{args.test}.result"
    bpseq_dir = work / "bpseq"
    bpseq_dir.mkdir(exist_ok=True)

    t0 = time.time()
    # Cache key: what the model was actually trained on and with.  A file that
    # merely exists proves nothing -- an earlier buggy variants build wrote
    # lists under these same names (amendment A-08), so a stale model.pth would
    # be silently reused for a different experiment.
    #
    # The stamp lives in the run's own directory.  It used to live in the
    # shared output directory, where every run overwrote the previous run's
    # key: with --jobs above 1 two runs would each see the other's stamp and
    # delete their own freshly trained model, and even serially the second
    # invocation of a finished condition found a foreign key and retrained it
    # (amendment A-12).
    stamp = work / "train_stamp.json"
    key = train_key(args, variant, seed)
    if param.exists() and stamp.exists():
        if json.loads(stamp.read_text()) != key:
            print(f"  {variant.stem} seed {seed}: stamp differs, retraining")
            param.unlink()
            if result.exists():
                result.unlink()
    elif param.exists():
        print(f"  {variant.stem} seed {seed}: no stamp, retraining")
        param.unlink()
        if result.exists():
            result.unlink()

    if not param.exists():
        cmd = (f"{MX_ENV}/mxfold2 train --gpu {args.gpu} --epochs {args.epochs} --seed {seed} "
               f"{ARCH} --param {param} --save-config {work / 'model.conf'} "
               f"--disable-progress-bar {variant}")
        rc = run(cmd, work / "train.log")
        if rc != 0:
            return {"condition": variant.stem, "seed": seed, "status": f"train_failed_rc{rc}",
                    "train_list": str(variant), "minutes": round((time.time() - t0) / 60, 1)}
        stamp.write_text(json.dumps(key, indent=2))
    train_min = (time.time() - t0) / 60

    # Training and prediction finish independently, and an interrupted predict
    # leaves a short result file behind.  Completion is therefore decided by
    # reading the result and checking it covers the test list exactly, not by
    # the file existing.
    cols = ["file", "length", "time", "score", "TP", "TN", "FP", "FN", "SEN", "PPV", "F", "MCC"]
    expected = [pathlib.Path(line.split()[0]).stem
                for line in open(args.test_list) if line.strip()]

    def read_result():
        if not result.exists():
            return None
        vals = list(csv.DictReader(result.open(), fieldnames=cols))
        got = [pathlib.Path(r["file"]).stem for r in vals if r["file"]]
        if len(got) != len(expected) or set(got) != set(expected):
            return None
        return vals

    vals = read_result()
    if vals is None:
        if result.exists():
            print(f"  {variant.stem} seed {seed}: result incomplete, predicting again")
            result.unlink()
        cmd = (f"{MX_ENV}/mxfold2 predict @{work / 'model.conf'} --gpu {args.gpu} "
               f"--result {result} --bpseq {bpseq_dir} {args.test_list}")
        rc = run(cmd, work / "predict.log")
        if rc != 0:
            return {"condition": variant.stem, "seed": seed, "status": f"predict_failed_rc{rc}",
                    "train_list": str(variant), "minutes": round(train_min, 1)}
        vals = read_result()
        if vals is None:
            return {"condition": variant.stem, "seed": seed,
                    "status": "predict_incomplete", "train_list": str(variant),
                    "minutes": round(train_min, 1)}

    n = len(vals)
    ident = parse_variant(variant.stem)
    return {
        "condition": variant.stem, "seed": seed, "status": "ok",
        "base_condition": ident["condition"], "arm": ident["arm"],
        "removal_seed": "" if ident["removal_seed"] is None else ident["removal_seed"],
        "device": f"gpu{args.gpu}" if args.gpu >= 0 else "cpu",
        "epochs": args.epochs,
        "train_list": str(variant), "n_train": sum(1 for _ in variant.open()),
        "train_list_sha256": hashlib.sha256(variant.read_bytes()).hexdigest()[:16],
        "n_test": n,
        "ppv": round(sum(float(r["PPV"]) for r in vals) / n, 6),
        "sen": round(sum(float(r["SEN"]) for r in vals) / n, 6),
        "f": round(sum(float(r["F"]) for r in vals) / n, 6),
        "minutes": round(train_min, 1),
        "result_file": str(result),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--test-list", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--only", nargs="*", default=[], help="restrict to these variant stems")
    args = ap.parse_args()

    vdir = pathlib.Path(args.variants)
    built = {r["condition"]: r for r in csv.DictReader((vdir / "variants.tsv").open(), delimiter="\t")}
    variants = sorted(p for p in vdir.glob("*.lst"))
    if args.only:
        # Honour the order --only was given in, rather than the glob's
        # alphabetical one.  C2 is the primary control and C1 the sensitivity
        # check, so an alphabetical queue runs them in the wrong order and a
        # batch cut short leaves the primary comparison unmade.
        rank = {o: i for i, o in enumerate(args.only)}
        variants = [p for p in variants
                    if any(p.stem == o or p.stem.startswith(o + "_")
                           for o in args.only)]
        variants = sorted(
            variants,
            key=lambda p: min((i for o, i in rank.items() if o in p.stem),
                              default=len(rank)))
    if not variants:
        raise SystemExit(f"no variant lists in {vdir}")

    outdir = pathlib.Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    jobs = []
    for v in variants:
        # Control lists carry their own removal seed in the name (…_C2_rseed2).
        # That is the removal seed, not the training seed: the training seed
        # still varies over --seeds, so a control arm gets as many trainings as
        # the A and B arms do.
        seeds = args.seeds
        for s in seeds:
            jobs.append((v, s))
    print(f"{len(jobs)} runs over {len(variants)} variants, {args.jobs} at a time, "
          f"{args.epochs} epochs each", file=sys.stderr)

    out = outdir / "ablation_results.tsv"

    def flush(rows):
        """Rewrite the table, merging with whatever is already on disk.

        Written after every completed run, not once at the end: a run takes
        about an hour, and a batch that was killed or that hit the GPU
        timeout used to discard every finished run in it.  Merging is keyed on
        the full (condition, seed) pair, so a rerun replaces its own row and
        leaves the other batches' rows alone.
        """
        merged = rows
        if out.exists():
            prior = list(csv.DictReader(open(out), delimiter="\t"))
            fresh = {(r["condition"], str(r["seed"])) for r in rows}
            merged = [r for r in prior
                      if (r["condition"], str(r["seed"])) not in fresh] + rows
        keys = sorted({k for r in merged for k in r})
        tmp = out.with_suffix(".tsv.tmp")
        with tmp.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys, delimiter="\t")
            w.writeheader()
            w.writerows(merged)
        tmp.replace(out)

    rows = []
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        futures = [ex.submit(one_condition, args, v, s, outdir) for v, s in jobs]
        for fut in futures:
            r = fut.result()
            # n_removed belongs to the condition the arm is built from, which
            # is what parse_variant recovers; the control arms remove exactly
            # as many RNAs as the B arm they control for.
            base = r.get("base_condition") or parse_variant(r["condition"])["condition"]
            r["n_removed"] = built.get(base, {}).get("n_removed", "")
            rows.append(r)
            flush(rows)
            print(f"  {r['condition']:<22} seed {r['seed']}  {r['status']:<12} "
                  f"F={r.get('f', '')}  {r.get('minutes', '')} min", flush=True)
    flush(rows)
    (outdir / "budget.json").write_text(json.dumps({
        "epochs": args.epochs, "seeds": args.seeds, "architecture": ARCH,
        "note": "budget fixed across conditions and below the published one; "
                "only differences between arms are interpreted",
    }, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
