#!/usr/bin/env python3
"""Tier C audit of sincFold: rescore the authors' own per-sequence predictions.

sincFold publishes, for its TR0/TS0 experiment, the predicted structure of
every test RNA for its own method and for five competitors, together with the
dataset it scored and the scoring function it used.  That is the strongest
evidence this project can get short of retraining: the audit does not depend on
reproducing a checkpoint, only on reading the predictions the paper's numbers
were computed from.

The published predictions are rescored with the authors' own ``f1_strict`` and
their own ``dot2bp`` parser, imported from the repository rather than
reimplemented, and the result is checked against the published mean before any
comparison is drawn.  The structure-transfer baseline is then scored with the
*same* function on the *same* references, which matters here more than usual:
``f1_strict`` returns 1.0 when the reference and the prediction are both empty,
where MXfold2's scorer -- and so every other number in this project -- charges
that case as 0.  Scoring our baseline with our own rule and dropping it into
their table would be comparing two different metrics.

Missing predictions are not treated as zeros.  Three competitors did not
produce a structure for every test RNA (REDfold 1288, UFold 1298), so every
comparison is reported twice: over the sequences the pair has in common, and
over the sequences every method has in common.

Usage:
    python scripts/audit/sincfold_tier_c.py --repo /data/rba5/vendor/sincFold \
        --predictions results/predictions/TS0_from_TR0.tsv.gz \
        --rfam results/tables/rfam/rfam_TS0.tsv \
        --outdir results/tables/sincfold
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import pathlib
import statistics
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from rba5 import datasets as ds  # noqa: E402
from rba5.stats import audit_comparison, paired_difference  # noqa: E402

PUBLISHED_SINCFOLD_TS0 = 0.631124123  # checked against, never tuned to
#: Which published predictions are dot-bracket strings rather than JSON pair
#: lists.  Taken verbatim from the TR0-TS0 cell of results/summary.ipynb (cell
#: 16), not from the notebook's other cells: the list differs per table, and
#: this is the only one that classifies RNAfold as dot-bracket.
DOTBRACKET = {"RNAstructure", "LinearFold", "REDfold", "RNAfold",
              "LinearFold-C", "LinearFold-V", "LinearPartition-C",
              "LinearPartition-V", "MXfold2"}
#: Our baselines, named as they appear in results/predictions/*.tsv.gz.
OURS = ["B1f_transfer_filtered", "B0_RNAfold", "B3_retrieval_or_fold"]


def load_official(repo: pathlib.Path):
    """Lift the authors' own parser and scorer out of their source files.

    ``sincfold.metrics`` imports torch, grakel and scikit-learn at module level
    for the graph-kernel metrics, but ``f1_strict``, ``dot2bp`` and
    ``fold2bp`` are pure Python and use none of them.  Rather than install a
    GPU stack to reach two functions -- or retype them here, where they could
    drift from the published rule without anyone noticing -- their definitions
    are extracted from the repository's own files by AST and executed
    unmodified, so the scoring code really is the authors' bytes and can be
    diffed against the checkout.
    """
    import ast

    wanted = {
        repo / "src" / "sincfold" / "metrics.py": ["f1_strict"],
        repo / "src" / "sincfold" / "utils.py": ["MATCHING_BRACKETS", "fold2bp", "dot2bp"],
    }
    ns: dict = {}
    for path, names in wanted.items():
        tree = ast.parse(path.read_text())
        picked = []
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names:
                picked.append(node)
            elif isinstance(node, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id in names for t in node.targets):
                picked.append(node)
        got = {getattr(n, "name", None) or n.targets[0].id for n in picked}
        missing = set(names) - got
        if missing:
            raise SystemExit(f"{path} no longer defines {sorted(missing)}; "
                             "the checkout moved and the audit must be revisited")
        exec(compile(ast.Module(body=picked, type_ignores=[]), str(path), "exec"), ns)
    return ns["f1_strict"], ns["dot2bp"]


def read_csv_dict(path: pathlib.Path, key: str):
    with path.open(newline="") as fh:
        return {r[key]: r for r in csv.DictReader(fh)}


def read_predictions(path: pathlib.Path):
    """method -> {rna_id: folding string}, keeping every row as published."""
    out: dict[str, dict[str, str]] = {}
    with path.open(newline="") as fh:
        for r in csv.DictReader(fh):
            out.setdefault(r["method"], {})[r["id"]] = r["folding"]
    return out


def read_ours(path: pathlib.Path):
    """Our stored per-sequence predictions, as 1-based pair lists."""
    out: dict[str, dict[str, list]] = {}
    with gzip.open(path, "rt", newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if r["method"] not in OURS:
                continue
            pairs = [[int(a), int(b)]
                     for a, b in (p.split("-") for p in r["pairs"].split(",") if p)]
            out.setdefault(r["method"], {})[r["rna_id"]] = sorted(pairs)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--rfam", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--test", default="TS0")
    args = ap.parse_args()

    repo = pathlib.Path(args.repo)
    f1_strict, dot2bp = load_official(repo)
    outdir = pathlib.Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    dataset = read_csv_dict(repo / "data" / "TR0-TS0.csv", "id")
    splits = list(csv.DictReader((repo / "data" / "TR0-TS0_splits.csv").open()))
    preds = read_predictions(repo / "results" / "TR0-TS0.csv")
    test_ids = sorted(r["id"] for r in splits if r["partition"] == args.test)

    # ---- 1. Does their data describe the same test set as ours? -------------
    ours_ds = ds.load(args.test)
    cmp_rows = []
    agree = {"id": 0, "sequence": 0, "pairs": 0, "length": 0}
    for i in test_ids:
        row = dataset.get(i)
        if row is None or i not in ours_ds:
            cmp_rows.append({"rna_id": i, "in_theirs": row is not None,
                             "in_ours": i in ours_ds})
            continue
        agree["id"] += 1
        their_seq = row["sequence"].upper().replace("T", "U")
        our_seq = ours_ds[i].seq.upper().replace("T", "U")
        their_bp = sorted(json.loads(row["base_pairs"]))
        our_bp = sorted([list(p) for p in ours_ds[i].pairs])
        same_seq, same_bp = their_seq == our_seq, their_bp == our_bp
        agree["sequence"] += same_seq
        agree["pairs"] += same_bp
        agree["length"] += len(their_seq) == len(our_seq)
        if not (same_seq and same_bp):
            cmp_rows.append({
                "rna_id": i, "in_theirs": True, "in_ours": True,
                "same_sequence": same_seq, "same_pairs": same_bp,
                "their_length": len(their_seq), "our_length": len(our_seq),
                "their_n_pairs": len(their_bp), "our_n_pairs": len(our_bp),
            })
    print(f"[dataset] {len(test_ids)} test ids in their split; "
          f"{agree['id']} also in ours")
    for k in ("length", "sequence", "pairs"):
        print(f"  identical {k}: {agree[k]}/{agree['id']}")
    with (outdir / "dataset_comparison.tsv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=sorted({k for r in cmp_rows for k in r}),
                           delimiter="\t")
        w.writeheader()
        w.writerows(cmp_rows)

    refs = {i: sorted(json.loads(dataset[i]["base_pairs"]))
            for i in test_ids if i in dataset}

    # ---- 2. Reproduce the published table ----------------------------------
    per_seq: dict[str, dict[str, float]] = {}
    for method, folds in sorted(preds.items()):
        scores = {}
        for i, folding in folds.items():
            if i not in refs:
                continue
            bp = dot2bp(folding) if method in DOTBRACKET else json.loads(folding)
            if bp is False:  # their parser rejects an unbalanced string
                continue
            scores[i] = f1_strict(refs[i], [list(p) for p in bp])[2]
        per_seq[method] = scores
        print(f"[published] {method:<20} n={len(scores):<5} "
              f"mean F1={statistics.fmean(scores.values()):.9f}")

    got = statistics.fmean(per_seq["sincFold"].values())
    delta = abs(got - PUBLISHED_SINCFOLD_TS0)
    print(f"[check] sincFold TS0 reproduced {got:.9f} vs published "
          f"{PUBLISHED_SINCFOLD_TS0:.9f}  (delta {delta:.2e})")
    if delta > 1e-6:
        print("[check] MISMATCH -- the audit stops here rather than comparing "
              "against a table it cannot reproduce", file=sys.stderr)
        raise SystemExit(2)

    # ---- 3. Score our baselines with THEIR function on THEIR references -----
    ours = read_ours(pathlib.Path(args.predictions))
    for method, pairs in ours.items():
        scores = {i: f1_strict(refs[i], pairs[i])[2] for i in refs if i in pairs}
        per_seq[f"ours:{method}"] = scores
        print(f"[ours] {method:<24} n={len(scores):<5} "
              f"mean F1={statistics.fmean(scores.values()):.9f} "
              f"(their f1_strict, their references)")

    # ---- 4. Tables ---------------------------------------------------------
    rfam = {r["rna_id"]: r for r in
            csv.DictReader(open(args.rfam), delimiter="\t")}
    clusters = {i: rfam.get(i, {}).get("rfam_acc", "unknown") for i in refs}
    common_all = set.intersection(*(set(s) for s in per_seq.values()))
    print(f"[coverage] {len(common_all)} sequences predicted by every method")

    with (outdir / "per_sequence_f1.tsv.gz").open("wb") as raw, \
            gzip.open(raw, "wt", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["rna_id", "method", "f1_strict", "rfam_acc", "n_ref_pairs"])
        for method, scores in sorted(per_seq.items()):
            for i, v in sorted(scores.items()):
                w.writerow([i, method, round(v, 9), clusters[i], len(refs[i])])

    summary = []
    for method, scores in sorted(per_seq.items(), key=lambda kv: -statistics.fmean(kv[1].values())):
        sub = {i: scores[i] for i in common_all}
        summary.append({
            "method": method, "n": len(scores),
            # Nine decimals, not six: the reproduction claim in the manuscript
            # is that their value and ours agree to that precision, and a
            # six-decimal table cannot support it.
            "mean_f1": round(statistics.fmean(scores.values()), 9),
            "n_common": len(common_all),
            "mean_f1_common": round(statistics.fmean(sub.values()), 9),
            "source": "ours" if method.startswith("ours:") else "published",
        })
    with (outdir / "table_with_baseline.tsv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]), delimiter="\t")
        w.writeheader()
        w.writerows(summary)
    print(f"\n[table] over the {len(common_all)} sequences every method covers:")
    for r in sorted(summary, key=lambda r: -r["mean_f1_common"]):
        print(f"  {r['method']:<28} {r['mean_f1_common']:.6f}  "
              f"({r['source']}, n={r['n']})")

    # ---- 5. Paired comparisons against the baseline -------------------------
    base = per_seq["ours:B1f_transfer_filtered"]
    cmps = []
    for method, scores in sorted(per_seq.items()):
        if method.startswith("ours:"):
            continue
        shared = sorted(set(scores) & set(base))
        d = paired_difference({i: scores[i] for i in shared},
                              {i: base[i] for i in shared},
                              {i: clusters[i] for i in shared}, n_boot=10_000)
        cmps.append({
            "method": method, "n_shared": len(shared),
            "n_family": d["n_cluster"],
            "mean_method": round(statistics.fmean(scores[i] for i in shared), 6),
            "mean_baseline": round(statistics.fmean(base[i] for i in shared), 6),
            "diff_method_minus_baseline": round(d["diff"], 6),
            "ci_low": round(d["ci_low"], 6), "ci_high": round(d["ci_high"], 6),
            "supported": d["excludes_zero"],
            "wins": d["wins"], "losses": d["losses"], "ties": d["ties"],
        })
        print(f"  {method:<20} - baseline = {d['diff']:+.4f} "
              f"[{d['ci_low']:+.4f}, {d['ci_high']:+.4f}] "
              f"{'supported' if d['excludes_zero'] else 'not supported'}  "
              f"W/L/T {d['wins']}/{d['losses']}/{d['ties']}")
    # ---- 6. The verdict, with the leader comparison actually testable -------
    # Every other audited table gives aggregates for the competitors, so
    # whether the baseline beats the *published leader* can only be stated
    # numerically.  Here the competitors' own per-sequence predictions are
    # published, so the leader comparison carries a paired interval too -- the
    # one place in this project where it can.
    proposed = statistics.fmean(per_seq["sincFold"].values())
    competitors = {m: statistics.fmean(s.values()) for m, s in per_seq.items()
                   if not m.startswith("ours:") and m != "sincFold"}
    leader_name = max({**competitors, "sincFold": proposed}, key=lambda k:
                      competitors.get(k, proposed))
    leader_scores = per_seq.get(leader_name, per_seq["sincFold"])
    shared = sorted(set(leader_scores) & set(base))
    dl = paired_difference({i: base[i] for i in shared},
                           {i: leader_scores[i] for i in shared},
                           {i: clusters[i] for i in shared}, n_boot=10_000)
    shared_p = sorted(set(per_seq["sincFold"]) & set(base))
    dp = paired_difference({i: base[i] for i in shared_p},
                           {i: per_seq["sincFold"][i] for i in shared_p},
                           {i: clusters[i] for i in shared_p}, n_boot=10_000)
    verdict = audit_comparison(
        proposed, competitors, statistics.fmean(base.values()),
        supported=dp["excludes_zero"], supported_vs_leader=dl["excludes_zero"],
        proposed_name="sincFold")
    print("\n[verdict] sincFold Table, TS0")
    for k, v in verdict.items():
        print(f"  {k}: {v}")
    print(f"  baseline - published leader ({leader_name}) = {dl['diff']:+.4f} "
          f"[{dl['ci_low']:+.4f}, {dl['ci_high']:+.4f}] over {dl['n_cluster']} families")
    with (outdir / "verdict.tsv").open("w", newline="") as fh:
        row = {"audit": "A03_sincFold", "table": "TS0", "tier": "C",
               "proposed": "sincFold", **verdict,
               "baseline_minus_leader": round(dl["diff"], 6),
               "baseline_minus_leader_ci_low": round(dl["ci_low"], 6),
               "baseline_minus_leader_ci_high": round(dl["ci_high"], 6),
               "n_family_clusters": dl["n_cluster"]}
        w = csv.DictWriter(fh, fieldnames=list(row), delimiter="\t")
        w.writeheader()
        w.writerow(row)

    with (outdir / "paired_vs_baseline.tsv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cmps[0]), delimiter="\t")
        w.writeheader()
        w.writerows(cmps)
    print(f"\nwrote {outdir}")


if __name__ == "__main__":
    main()
