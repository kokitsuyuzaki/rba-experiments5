"""Thermodynamic folding baseline (B0) and negative controls (B5)."""
from __future__ import annotations

import random
from collections.abc import Mapping, Sequence

import RNA as vienna

from .formats import RNA as RNARecord
from .formats import CANONICAL, dotbracket_to_pairs
from .similarity import align_global
from .transfer import resolve_conflicts, transfer_pairs

Pair = tuple[int, int]


def rnafold(seq: str) -> tuple[frozenset[Pair], float]:
    """ViennaRNA MFE structure with library defaults (no --noLP)."""
    fc = vienna.fold_compound(seq)
    db, mfe = fc.mfe()
    return dotbracket_to_pairs(db), mfe


def vienna_version() -> str:
    return vienna.__version__ if hasattr(vienna, "__version__") else str(vienna.version())


# --------------------------------------------------------------------------
# negative controls
# --------------------------------------------------------------------------
def random_template_transfer(
    query: RNARecord,
    templates: Mapping[str, RNARecord],
    *,
    rng: random.Random,
    complementarity_filter: bool = True,
    restrict_to: Sequence[str] | None = None,
) -> tuple[frozenset[Pair], str]:
    """B5a: transfer from a training RNA drawn uniformly at random."""
    keys = list(restrict_to) if restrict_to is not None else sorted(templates)
    pick = rng.choice(keys)
    pairs, _ = transfer_pairs(query.seq, templates[pick], complementarity_filter=complementarity_filter)
    return pairs, pick


def length_matched_transfer(
    query: RNARecord,
    templates: Mapping[str, RNARecord],
    *,
    rng: random.Random,
    tolerance: float = 0.1,
    complementarity_filter: bool = True,
) -> tuple[frozenset[Pair], str]:
    """B5b: random template drawn from those of comparable length.

    Separates "knowing a family's typical structure" from "exploiting sequence
    similarity": the template is the right size but not the right sequence.
    """
    lo, hi = query.length * (1 - tolerance), query.length * (1 + tolerance)
    pool = sorted(k for k, v in templates.items() if lo <= v.length <= hi)
    if not pool:
        pool = sorted(templates, key=lambda k: abs(templates[k].length - query.length))[:50]
    pick = rng.choice(pool)
    pairs, _ = transfer_pairs(query.seq, templates[pick], complementarity_filter=complementarity_filter)
    return pairs, pick


def shuffled_label_transfer(
    query: RNARecord,
    templates: Mapping[str, RNARecord],
    *,
    best_template_id: str,
    label_permutation: Mapping[str, str],
    complementarity_filter: bool = True,
) -> tuple[frozenset[Pair], str]:
    """B5c: keep the 1-NN search, but read the *wrong* structure label.

    ``label_permutation`` maps template id -> the id whose structure is used.
    Built once per experiment (optionally within family) so that the control is
    reproducible.
    """
    donor_id = label_permutation[best_template_id]
    donor = templates[donor_id]
    chimera = RNARecord(donor_id, templates[best_template_id].seq if len(templates[best_template_id].seq) == len(donor.seq) else donor.seq, donor.pairs)
    pairs, _ = transfer_pairs(query.seq, chimera, complementarity_filter=complementarity_filter)
    return pairs, donor_id


def permute_labels(ids: Sequence[str], *, rng: random.Random, groups: Mapping[str, str] | None = None) -> dict[str, str]:
    """A derangement of structure labels, optionally within family groups."""
    ids = list(ids)
    if groups is None:
        order = ids[:]
        rng.shuffle(order)
        # rotate to avoid fixed points where possible
        if len(order) > 1:
            order = order[1:] + order[:1]
        return dict(zip(ids, order))
    out: dict[str, str] = {}
    by_group: dict[str, list[str]] = {}
    for i in ids:
        by_group.setdefault(groups.get(i, "unknown"), []).append(i)
    for members in by_group.values():
        order = members[:]
        rng.shuffle(order)
        if len(order) > 1:
            order = order[1:] + order[:1]
        out.update(dict(zip(members, order)))
    return out
