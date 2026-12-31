"""A run's identity must be recoverable from its variant list's name.

The old code derived the condition with
``stem.replace("_B", "").split("_C_")[0]``, which matches no control name at
all: ``E4_id70_C2_rseed3`` came back unchanged, failed the lookup, and left the
control arms with an empty removal count.  Nothing downstream could then tell a
control apart from the removal it controls for, which is the whole point of the
arm.
"""
from __future__ import annotations

import importlib.util
import pathlib

import pytest

_spec = importlib.util.spec_from_file_location(
    "train_mxfold2_variants",
    pathlib.Path(__file__).resolve().parents[1]
    / "scripts" / "ablation" / "train_mxfold2_variants.py",
)
tmv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tmv)
parse_variant = tmv.parse_variant


@pytest.mark.parametrize("stem,condition,arm,rseed", [
    ("E0_full", "E0_full", "A", None),
    ("E4_id70_B", "E4_id70", "B", None),
    ("E5_id60_B", "E5_id60", "B", None),
    ("E6_family_B", "E6_family", "B", None),
    ("E7b_family_or_clan_B", "E7b_family_or_clan", "B", None),
    ("E4_id70_C1_rseed1", "E4_id70", "C1", 1),
    ("E4_id70_C2_rseed3", "E4_id70", "C2", 3),
    ("E7b_family_or_clan_C2_rseed2", "E7b_family_or_clan", "C2", 2),
])
def test_parse(stem, condition, arm, rseed):
    got = parse_variant(stem)
    assert got == {"condition": condition, "arm": arm, "removal_seed": rseed}


def test_control_and_removal_share_a_condition():
    """What the n_removed lookup depends on: a C arm resolves to the same
    condition as the B arm it is the control for."""
    b = parse_variant("E6_family_B")
    c = parse_variant("E6_family_C2_rseed2")
    assert b["condition"] == c["condition"] == "E6_family"
    assert b["arm"] != c["arm"]


def test_the_old_rule_would_have_failed_here():
    """Regression guard: the expression this replaced, spelled out."""
    stem = "E4_id70_C2_rseed3"
    old = stem.replace("_B", "").split("_C_")[0]
    assert old == stem  # it recovered nothing
    assert parse_variant(stem)["condition"] == "E4_id70"


def test_removal_seed_is_separate_from_the_training_seed():
    """A name carries the removal seed only; the training seed comes from
    --seeds, so the two can never be read off each other."""
    assert parse_variant("E4_id70_C2_rseed3")["removal_seed"] == 3
    assert "train_seed" not in parse_variant("E4_id70_C2_rseed3")


def test_only_order_is_honoured_over_alphabetical():
    """The queue must run --only's order, not the glob's.

    C2 is the primary control and C1 the sensitivity check, so an alphabetical
    queue puts C1 first and a batch cut short leaves the primary comparison
    unmade.  This is what happened to the E6 batch.
    """
    only = ["E6_family_B", "E6_family_C2_rseed1", "E6_family_C2_rseed2",
            "E6_family_C2_rseed3", "E6_family_C1_rseed1"]
    stems = sorted(only)  # what the glob hands over
    assert stems[1] == "E6_family_C1_rseed1", "the alphabetical hazard"

    rank = {o: i for i, o in enumerate(only)}
    ordered = sorted(stems, key=lambda p: min(
        (i for o, i in rank.items() if o in p), default=len(rank)))
    assert ordered == only
    assert ordered[1].startswith("E6_family_C2"), "C2 must come before C1"


def test_a_prefix_in_only_keeps_its_members_together():
    """A condition-level --only still works, and does not scramble its arms."""
    only = ["E6_family", "E4_id70"]
    stems = sorted(["E4_id70_B", "E4_id70_C2_rseed1",
                    "E6_family_B", "E6_family_C2_rseed1"])
    rank = {o: i for i, o in enumerate(only)}
    ordered = sorted(stems, key=lambda p: min(
        (i for o, i in rank.items() if o in p), default=len(rank)))
    assert [s.split("_")[0] for s in ordered] == ["E6", "E6", "E4", "E4"]
