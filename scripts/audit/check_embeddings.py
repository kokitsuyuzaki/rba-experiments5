#!/usr/bin/env python
"""Does every RNA actually have the embedding the model will be given?

Round 5 §6.  ``src/dataset.py`` in rna-llm-folding reads each id out of the
HDF5 file and, when the id is absent, puts an all-zero ``L x d`` matrix in
its place:

    if seq_id in embeddings:
        self.embeddings[seq_id] = torch.from_numpy(embeddings[seq_id][()])
    else:
        L = len(self.sequences[k])
        self.embeddings[seq_id] = torch.zeros((L, emb_dim))

Nothing is printed.  A run with half its features missing looks exactly like
a run with all of them, and scores like a worse model rather than a broken
one.  Before any conclusion is drawn about which foundation model survives
duplicate removal, this script establishes that each model was actually
given its features.

It also checks the first axis against the sequence length: the loader does
not, and an embedding off by one row would be silently consumed and would
misalign every position after the offset.

Usage::

    python scripts/audit/check_embeddings.py
    python scripts/audit/check_embeddings.py --dataset ArchiveII --embeddings rnafm
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from rba5 import rnallm  # noqa: E402

EMB_DIR = (rnallm.repo_root() / "data" / "embeddings")
OUT = ROOT / "results" / "tables" / "embeddings"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ArchiveII")
    ap.add_argument("--embeddings", nargs="*", default=None,
                    help="names without the dataset suffix; default, all present")
    args = ap.parse_args()

    import h5py

    ref = rnallm.load_sequences(args.dataset)
    names = args.embeddings
    if names is None:
        names = sorted(p.stem.replace(f"_{args.dataset}", "")
                       for p in EMB_DIR.glob(f"*_{args.dataset}.h5"))
    if not names:
        print(f"no embeddings for {args.dataset} in {EMB_DIR}")
        return 1

    OUT.mkdir(parents=True, exist_ok=True)
    rows, problems = [], []
    for name in names:
        path = EMB_DIR / f"{name}_{args.dataset}.h5"
        with h5py.File(path, "r") as fh:
            keys = set(fh.keys())
            first = fh[next(iter(fh))]
            dim = first.shape[1]
            missing = sorted(set(ref.index) - keys)
            wrong_len = []
            for rid in ref.index:
                if rid in keys and fh[rid].shape[0] != len(ref.sequence.loc[rid]):
                    wrong_len.append((rid, int(fh[rid].shape[0]),
                                      len(ref.sequence.loc[rid])))
        rows.append({
            "embedding": name, "dataset": args.dataset,
            "dim": int(dim), "n_in_file": len(keys), "n_in_dataset": len(ref),
            "n_missing": len(missing), "n_length_mismatch": len(wrong_len),
            "usable": len(missing) == 0 and len(wrong_len) == 0,
        })
        print(f"{name:12s} dim={dim:5d} file={len(keys):6d} dataset={len(ref):6d} "
              f"missing={len(missing):5d} length_mismatch={len(wrong_len):5d}"
              f"{'' if rows[-1]['usable'] else '   <-- NOT USABLE AS IS'}")
        for rid in missing[:5]:
            problems.append({"embedding": name, "rna_id": rid,
                             "problem": "missing", "detail": ""})
        for rid, got, want in wrong_len[:5]:
            problems.append({"embedding": name, "rna_id": rid,
                             "problem": "length_mismatch",
                             "detail": f"rows={got} sequence={want}"})

    pd.DataFrame(rows).to_csv(OUT / f"coverage_{args.dataset}.tsv",
                              sep="\t", index=False)
    if problems:
        pd.DataFrame(problems).to_csv(OUT / f"problems_{args.dataset}.tsv",
                                      sep="\t", index=False)
    print(f"wrote {(OUT / f'coverage_{args.dataset}.tsv').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
