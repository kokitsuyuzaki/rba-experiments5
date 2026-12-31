"""The removal experiment's control arm must actually be a control.

These tests exist because the first version of build_training_variants.py
produced a control set identical to the removal set for the family and clan
conditions (amendment A-08).  They pin the two properties that failure
violated, on synthetic data small enough to reason about by hand.
"""
from __future__ import annotations

import importlib.util
import pathlib
import random
import types

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location(
        "btv", ROOT / "scripts" / "ablation" / "build_training_variants.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


btv = _load()


def make_world(n_families=6, per_family=20):
    """Training RNAs in several families, two clans, two source databases."""
    rnas, strata, family = {}, {}, {}
    for f in range(n_families):
        for j in range(per_family):
            db = "RFAM" if f % 2 == 0 else "CRW"
            rid = f"bpRNA_{db}_{f:02d}{j:02d}"
            rnas[rid] = types.SimpleNamespace(length=100 + 10 * (j % 5), gc=0.4 + 0.01 * (j % 5))
            family[rid] = f"RF{f:05d}"
            strata[rid] = btv.stratum(rnas[rid], btv.source_db(rid))
    return rnas, strata, family


def test_source_db_reads_provenance_not_family():
    assert btv.source_db("bpRNA_CRW_15639") == "CRW"
    assert btv.source_db("bpRNA_RFAM_5678") == "RFAM"
    assert btv.source_db("bpRNA_tmRNA_42") == "tmRNA"
    assert btv.source_db("something_else") == "OTHER"


def test_matching_variables_exclude_family():
    """A stratum must not determine membership of a whole-family removal."""
    rnas, strata, family = make_world()
    removed = {k for k in rnas if family[k] == "RF00000"}
    removed_strata = {strata[k] for k in removed}
    kept_in_same_strata = {k for k in rnas if k not in removed and strata[k] in removed_strata}
    # If family were a matching variable this set would be empty, and the
    # control would have nowhere to draw from but the removed set itself.
    assert kept_in_same_strata, "no kept RNA shares a stratum with the removed family"


def test_control_overlaps_b_only_by_chance():
    """C draws from the whole set, so some overlap is expected -- but far less
    than the total overlap the family-matched version produced."""
    rnas, strata, family = make_world()
    removed = {k for k in rnas if family[k] in {"RF00000", "RF00001"}}
    pool = sorted(rnas)
    expected = len(removed) / len(rnas)          # ~1/3 here
    for seed in (1, 2, 3):
        c2 = btv.matched_random_removal(pool, removed, strata, random.Random(seed))
        reproduced = len(c2 & removed) / len(removed)
        assert reproduced < 0.95, "control reproduces B: not a control"
        assert abs(reproduced - expected) < 0.25, "overlap far from chance"


def test_control_removes_the_same_number():
    rnas, strata, family = make_world()
    removed = {k for k in rnas if family[k] == "RF00003"}
    pool = sorted(rnas)
    assert len(btv.matched_random_removal(pool, removed, strata, random.Random(7))) == len(removed)
    assert len(btv.uniform_random_removal(pool, len(removed), random.Random(7))) == len(removed)


def test_whole_family_removal_is_identifiable():
    """The failure that motivated these tests: B == C for E6."""
    rnas, strata, family = make_world()
    removed = {k for k in rnas if family[k] == "RF00002"}
    c2 = btv.matched_random_removal(sorted(rnas), removed, strata, random.Random(1))
    reproduced = len(removed & c2) / len(removed)
    # The bug this file exists for returned exactly 1.0 here.
    assert reproduced < 0.95, "whole-family removal is not identifiable"


def test_seeds_differ_and_repeat():
    rnas, strata, family = make_world()
    removed = {k for k in rnas if family[k] == "RF00004"}
    pool = sorted(rnas)
    runs = {s: btv.matched_random_removal(pool, removed, strata, random.Random(s)) for s in (1, 2, 3)}
    assert runs[1] != runs[2] and runs[2] != runs[3], "different seeds gave the same control"
    again = btv.matched_random_removal(pool, removed, strata, random.Random(1))
    assert again == runs[1], "same seed did not reproduce"


def test_matching_balances_source_database():
    """C2 should mirror B's provenance mix more closely than C1 does."""
    rnas, strata, family = make_world(n_families=8, per_family=40)
    removed = {k for k in rnas if family[k] in {"RF00000", "RF00002"}}  # all RFAM
    pool = sorted(rnas)
    share = lambda s: sum(btv.source_db(k) == "RFAM" for k in s) / len(s)
    target = share(removed)
    c2 = share(btv.matched_random_removal(pool, removed, strata, random.Random(5)))
    c1 = share(btv.uniform_random_removal(pool, len(removed), random.Random(5)))
    assert abs(c2 - target) <= abs(c1 - target)
