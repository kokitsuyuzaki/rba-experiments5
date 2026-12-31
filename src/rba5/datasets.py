"""Dataset registry and cache for RBA5.

Every dataset is addressed by a short name (``TR0``, ``TS0``, ``bpRNAnew``,
...) that resolves to a list file shipped with the original release, so the
exact membership comes from the authors rather than from a glob over a
directory.  Loaded sets are cached as pickles under
``$RBA5_DATA_ROOT/cache/datasets`` keyed by the list file's sha256, so a
changed list invalidates its cache.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import pickle
from collections.abc import Mapping

from .formats import INDEX_GAP_REPAIRS, INVALID_PARTNER_REPAIRS, RNA, id_from_path, read_bpseq

DATA_ROOT = pathlib.Path(os.environ.get("RBA5_DATA_ROOT", "/data/rba5"))
EXTRACT = DATA_ROOT / "extract"
CACHE = DATA_ROOT / "cache" / "datasets"

# name -> (list file, root the list's relative paths are resolved against)
REGISTRY: dict[str, tuple[str, str]] = {
    # bpRNA-1m split of Singh et al. (SPOT-RNA), as redistributed by MXfold2
    "TR0": ("bpRNA/data/TR0-canonicals.lst", "bpRNA"),
    "VL0": ("bpRNA/data/VL0-canonicals.lst", "bpRNA"),
    "TS0": ("bpRNA/data/TS0-canonicals.lst", "bpRNA"),
    # families new since Rfam 12.2, built by Sato et al. for family-wise CV
    "bpRNAnew": ("bpRNAnew/data/bpRNAnew.nr500.canonicals.lst", "bpRNAnew"),
    # Rivas et al. benchmark
    "TrainSetA": ("Rivas/data/TrainSetA.lst", "Rivas"),
    "TestSetA": ("Rivas/data/TestSetA.lst", "Rivas"),
    "TrainSetB": ("Rivas/data/TrainSetB.lst", "Rivas"),
    "TestSetB": ("Rivas/data/TestSetB.lst", "Rivas"),
    # ArchiveII and RNAStrAlign, as redistributed by MXfold2
    "archiveII": ("archiveII/data/archiveII.lst", "archiveII"),
    "RNAStrAlign600-train": ("RNAStrAlign/data/RNAStrAlign600-train.lst", "RNAStrAlign"),
}


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def list_file(name: str) -> pathlib.Path:
    rel, _root = REGISTRY[name]
    return EXTRACT / rel


def load(name: str, *, use_cache: bool = True) -> dict[str, RNA]:
    """Load a registered dataset as ``{rna_id: RNA}``."""
    if name not in REGISTRY:
        raise KeyError(f"unknown dataset {name!r}; known: {sorted(REGISTRY)}")
    rel, root = REGISTRY[name]
    lst = EXTRACT / rel
    if not lst.exists():
        raise FileNotFoundError(f"{lst} missing; see docs/data_dictionary.md")
    base = EXTRACT / root
    key = CACHE / f"{name}.{_sha256(lst)}.pkl"
    if use_cache and key.exists():
        with key.open("rb") as fh:
            return pickle.load(fh)

    paths: list[pathlib.Path] = []
    for line in lst.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        p = base / line
        if not p.exists():  # lists are relative to the tarball's own data/ dir
            p = base / line.lstrip("./")
        paths.append(p)

    # The published identifier is the file's basename, and that is what the
    # authors' own result files key on, so it is kept wherever it is unique.
    # RNAStrAlign reuses 44 basenames across its family directories (the same
    # organism appears in SRP and tmRNA, for instance), and those are
    # disambiguated by prefixing the family directory.
    ids = [id_from_path(p) for p in paths]
    seen: dict[str, int] = {}
    for i in ids:
        seen[i] = seen.get(i, 0) + 1
    before_bad = dict(INVALID_PARTNER_REPAIRS)
    before_gap = set(INDEX_GAP_REPAIRS)
    out: dict[str, RNA] = {}
    for p, short in zip(paths, ids):
        rid = short if seen[short] == 1 else f"{p.parent.name}/{short}"
        rna = read_bpseq(p, rid, invalid_partner="unpaired")
        if rna.rna_id in out:
            raise ValueError(f"{name}: duplicate id {rna.rna_id} ({p})")
        out[rna.rna_id] = rna
    repairs = {
        "n_invalid_partner_repairs": sum(
            v - before_bad.get(k, 0) for k, v in INVALID_PARTNER_REPAIRS.items()
        ),
        "n_files_with_index_gaps": len(set(INDEX_GAP_REPAIRS) - before_gap),
    }
    if use_cache:
        CACHE.mkdir(parents=True, exist_ok=True)
        with key.open("wb") as fh:
            pickle.dump(out, fh, protocol=5)
        key.with_suffix(".repairs.json").write_text(json.dumps(repairs))
    return out


def repairs(name: str) -> dict[str, int]:
    """Annotation repairs applied when this dataset was last read from disk."""
    rel, _root = REGISTRY[name]
    side = CACHE / f"{name}.{_sha256(EXTRACT / rel)}.repairs.json"
    if side.exists():
        return json.loads(side.read_text())
    load(name, use_cache=True)
    return json.loads(side.read_text()) if side.exists() else {}


def summarize(name: str, data: Mapping[str, RNA] | None = None) -> dict[str, float | int | str]:
    d = data if data is not None else load(name)
    lens = sorted(v.length for v in d.values())
    npairs = [len(v.pairs) for v in d.values()]
    n_amb = sum(1 for v in d.values() if any(c not in "ACGU" for c in v.seq))
    return {
        "dataset": name,
        "n": len(d),
        "len_min": lens[0],
        "len_median": lens[len(lens) // 2],
        "len_max": lens[-1],
        "len_mean": round(sum(lens) / len(lens), 1),
        "pairs_mean": round(sum(npairs) / len(npairs), 1),
        "n_with_ambiguous": n_amb,
        "n_unpaired_structures": sum(1 for v in d.values() if not v.pairs),
        "list_file": str(list_file(name)),
        "list_sha256_16": _sha256(list_file(name)),
        **repairs(name),
    }
