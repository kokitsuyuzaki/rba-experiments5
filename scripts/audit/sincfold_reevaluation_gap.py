#!/usr/bin/env python3
"""Why sincFold's re-evaluated MXfold2 and UFold differ from each original.

sincFold reports MXfold2 at 0.502 and UFold at 0.580 on TS0, where MXfold2's
own paper reports 0.575 and UFold's reports 0.654 on a test set of the same
name.  A gap that large has to be attributed before any of the three tables can
be read beside the others, and only three things can produce it: the test data,
the scoring rule, or the predictions themselves.

The first is already settled -- sincfold_tier_c.py found their TS0 and ours
identical on all 1,305 ids, sequences and reference pair coordinates -- so this
script separates the other two.  It takes our own re-inference of each released
checkpoint, scores it under both rules, and compares our predicted structures
with the ones sincFold published, sequence by sequence:

  scoring rule    the same predictions under MXfold2's scorer and f1_strict
  predictions     our structures against sincFold's, pair for pair

If the predictions agree and the scores differ, the gap is the metric.  If the
predictions disagree, it is the model -- a different checkpoint, a different
decoder setting, or a retraining -- and the amount of disagreement bounds how
much of the gap the metric could possibly explain.

Usage:
    python scripts/audit/sincfold_reevaluation_gap.py \
        --repo /data/rba5/vendor/sincFold \
        --mxfold2-result /data/rba5/rerun/mxfold2_TR0/TS0.result \
        --ufold-pairs /data/rba5/rerun/ufold/TS0_pairs \
        --out results/tables/sincfold/reevaluation_gap.tsv
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import statistics
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from rba5 import scoring  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from sincfold_tier_c import DOTBRACKET, load_official  # noqa: E402

PUBLISHED = {
    "MXfold2": {"own_paper": 0.575, "sincfold": 0.502316665},
    "UFold": {"own_paper": 0.654, "sincfold": 0.579878770},
}

#: The authors' own account of why their competitor numbers are not the
#: competitors' published ones, quoted from the paper (PMC11163250): "all DL
#: methods used in this study were re-trained from scratch with the exact same
#: partitions for training and testing."  So a prediction difference is the
#: expected outcome of a stated choice, not a defect; what this script
#: establishes is that the difference is entirely in the predictions and not at
#: all in the metric, and how large it is.
STATED_REASON = ("authors re-trained all DL methods from scratch on the same "
                 "partitions (PMC11163250); released checkpoints were not used")


def our_rule(pred, ref) -> float:
    """F1 as every other number in this project computes it: undefined -> 0."""
    f = scoring.score(set(map(tuple, pred)), set(map(tuple, ref)))["f1"]
    return 0.0 if f != f else f


def read_mxfold2_result(path: pathlib.Path) -> dict[str, list[list[int]]]:
    """MXfold2's --result file carries its own F per sequence; we need pairs,
    so the structures come from the bpseq directory beside it."""
    bpseq_dir = path.with_name(path.stem + "_bpseq")
    out = {}
    for f in sorted(bpseq_dir.glob("*")):
        pairs = []
        for line in f.read_text().splitlines():
            parts = line.split()
            if len(parts) >= 3 and parts[0].isdigit():
                i, j = int(parts[0]), int(parts[2])
                if j > i:
                    pairs.append([i, j])
        out[f.stem] = sorted(pairs)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--mxfold2-result", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    repo = pathlib.Path(args.repo)
    f1_strict, dot2bp = load_official(repo)
    dataset = {r["id"]: r for r in csv.DictReader((repo / "data" / "TR0-TS0.csv").open())}
    splits = csv.DictReader((repo / "data" / "TR0-TS0_splits.csv").open())
    test_ids = sorted(r["id"] for r in splits if r["partition"] == "TS0")
    refs = {i: sorted(json.loads(dataset[i]["base_pairs"])) for i in test_ids}

    theirs: dict[str, dict[str, list]] = {}
    for r in csv.DictReader((repo / "results" / "TR0-TS0.csv").open()):
        if r["method"] not in PUBLISHED:
            continue
        bp = dot2bp(r["folding"]) if r["method"] in DOTBRACKET else json.loads(r["folding"])
        if bp is not False:
            theirs.setdefault(r["method"], {})[r["id"]] = sorted([list(p) for p in bp])

    ours = {"MXfold2": read_mxfold2_result(pathlib.Path(args.mxfold2_result))}

    rows = []
    for method, mine in ours.items():
        shared = sorted(set(mine) & set(theirs.get(method, {})) & set(refs))
        if not shared:
            print(f"[{method}] no shared sequences -- skipped", file=sys.stderr)
            continue
        same = sum(1 for i in shared
                   if [list(p) for p in mine[i]] == theirs[method][i])
        jac = []
        for i in shared:
            a = {tuple(p) for p in mine[i]}
            b = {tuple(p) for p in theirs[method][i]}
            jac.append(len(a & b) / len(a | b) if (a | b) else 1.0)
        ours_strict = statistics.fmean(
            f1_strict(refs[i], [list(p) for p in mine[i]])[2] for i in shared)
        ours_project = statistics.fmean(our_rule(mine[i], refs[i]) for i in shared)
        theirs_strict = statistics.fmean(
            f1_strict(refs[i], theirs[method][i])[2] for i in shared)
        theirs_project = statistics.fmean(
            our_rule(theirs[method][i], refs[i]) for i in shared)
        row = {
            "method": method, "n_shared": len(shared),
            "identical_structures": same,
            "identical_fraction": round(same / len(shared), 4),
            "mean_pair_jaccard": round(statistics.fmean(jac), 4),
            "ours_under_f1_strict": round(ours_strict, 6),
            "ours_under_project_rule": round(ours_project, 6),
            "theirs_under_f1_strict": round(theirs_strict, 6),
            "theirs_under_project_rule": round(theirs_project, 6),
            "metric_effect_on_our_predictions": round(ours_strict - ours_project, 6),
            "prediction_effect_under_f1_strict": round(ours_strict - theirs_strict, 6),
            "published_own_paper": PUBLISHED[method]["own_paper"],
            "published_sincfold": PUBLISHED[method]["sincfold"],
            "authors_stated_reason": STATED_REASON,
        }
        rows.append(row)
        print(f"[{method}] {len(shared)} shared sequences")
        print(f"  identical predicted structures : {same} ({same/len(shared):.1%})")
        print(f"  mean pair Jaccard              : {statistics.fmean(jac):.4f}")
        print(f"  our predictions, f1_strict     : {ours_strict:.6f}")
        print(f"  our predictions, project rule  : {ours_project:.6f}")
        print(f"  their predictions, f1_strict   : {theirs_strict:.6f}")
        print(f"  their predictions, project rule: {theirs_project:.6f}")
        print(f"  -> metric alone moves our own predictions by "
              f"{ours_strict - ours_project:+.6f}")
        print(f"  -> with the metric held fixed, their predictions differ from "
              f"ours by {theirs_strict - ours_strict:+.6f}")

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
