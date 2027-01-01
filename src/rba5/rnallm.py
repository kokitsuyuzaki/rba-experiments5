"""Loader and official scoring for the rna-llm-folding benchmark suite.

Zablocki, Sanchez-Abadia, Bugnon, Milone, Stegmayer (2025),
"Comprehensive benchmarking of large language models for RNA secondary
structure prediction", Briefings in Bioinformatics, DOI 10.1093/bib/bbaf137.
Repository https://github.com/sinc-lab/rna-llm-folding at commit
278f5e3a9fe2551fca8819e6eb78b2785144f689.

Why this module exists
----------------------
The repository publishes per-sequence predictions for seven sequence
representations over five evaluation settings, which makes it the single
richest Tier C target in the audit.  Three things about it have to be got
right, and each is a place where a careless reader would go wrong:

1. **The training set is defined by the run script, not by the file name.**
   ``run_archiveii_kfold.py`` trains on ``partition != "test"`` within a
   fold, so the ``valid`` rows are in the training set.  ``run_bprna.py``
   concatenates ``TR0`` and ``VL0``.  :func:`training_ids` reads those rules
   off the scripts rather than guessing from partition names.

2. **The published aggregation zips reference and prediction rows by
   position.**  ``notebooks/gen_scores.ipynb`` does
   ``zip(test["base_pairs"].tolist(), preds["base_pairs"].tolist())`` and
   never joins on ``id``.  That is correct only as long as the row orders
   agree.  This module always joins on ``id`` and
   :func:`check_row_order` reports whether the positional shortcut would
   have given the same answer, so the audit does not inherit an assumption
   it has not tested.

3. **The scoring rule is theirs, not ours.**  :func:`f1_strict` below is a
   verbatim copy of ``src/metrics.py``'s function, including its corner
   case (empty reference and empty prediction score 1.0) and its use of
   ``tp2`` in the precision numerator against ``tp1`` in the denominator.
   It is copied rather than reimplemented so that a reproduction claim is a
   claim about their arithmetic.  Nothing here is tuned to make a published
   number come out: the published values are comparison targets.

Prediction files are named ``preds.csv`` for some methods and
``preds_test.csv`` or ``preds_new_test.csv`` for others; the repository's own
notebook handles this with a ``try``/``except``.  :func:`resolve_preds` does
the same lookup explicitly.
"""
from __future__ import annotations

import json
import os
from collections.abc import Iterable, Sequence
from pathlib import Path

import pandas as pd

#: The seven sequence representations benchmarked by the paper, in the order
#: ``notebooks/gen_scores.ipynb`` lists them.
LLMS = ["RiNALMo", "ERNIE-RNA", "rna-msm", "rnabert", "rnafm", "one-hot", "RNAErnie"]

#: Display names used in the paper for three of the directory names.
LLM_NAMES = {"rna-msm": "RNA-MSM", "rnafm": "RNA-FM", "rnabert": "RNABERT"}

#: The nine ArchiveII families, which are also the leave-one-family-out folds.
FAMFOLDS = ["5s", "16s", "23s", "grp1", "RNaseP", "srp", "telomerase", "tRNA", "tmRNA"]

#: Bracket classes used by the repository's dot-bracket parser, copied from
#: ``notebooks/gen_scores.ipynb``.  Note that ``B`` closes with ``a`` in the
#: original, which we keep rather than "fix".
MATCHING_BRACKETS = [["(", ")"], ["[", "]"], ["{", "}"], ["<", ">"], ["A", "a"], ["B", "a"]]


def repo_root(repo: str = "rna-llm-folding") -> Path:
    """Where a pinned checkout lives.

    Two sinc-lab repositories are audited with the same machinery because
    they share a scoring function and a data format: ``rna-llm-folding``
    (Zablocki et al. 2025) and ``sincFold`` (Bugnon et al. 2024, commit
    8916bfbf05072e8bad038af4d72c5d4ec3f3180d).  Sharing the code does not
    make them one audit; see ``results/tables/benchmark_registry.tsv`` for
    which of their test sets are actually distinct.
    """
    root = os.environ.get("RBA5_DATA_ROOT", "/data/rba5")
    return Path(root) / "vendor" / repo


# --------------------------------------------------------------------------
# Official scoring, copied verbatim from the repository
# --------------------------------------------------------------------------

def f1_strict(ref_bp, pre_bp):
    """F1 score strict, same as triangular but less efficient.

    Verbatim from ``src/metrics.py`` of the pinned commit.  Returns
    ``(recall, precision, f1)``.  Do not "simplify" this: the audit's claim
    is that their arithmetic reproduces, so it has to be their arithmetic.
    """
    # corner case when there are no positives
    if len(ref_bp) == 0 and len(pre_bp) == 0:
        return 1.0, 1.0, 1.0

    tp1 = 0
    for rbp in ref_bp:
        if rbp in pre_bp:
            tp1 = tp1 + 1
    tp2 = 0
    for pbp in pre_bp:
        if pbp in ref_bp:
            tp2 = tp2 + 1

    fn = len(ref_bp) - tp1
    fp = len(pre_bp) - tp1

    tpr = pre = f1 = 0.0
    if tp1 + fn > 0:
        tpr = tp1 / float(tp1 + fn)  # sensitivity (=recall =power)
    if tp1 + fp > 0:
        pre = tp2 / float(tp1 + fp)  # precision (=ppv)
    if tpr + pre > 0:
        f1 = 2 * pre * tpr / (pre + tpr)  # F1 score

    return tpr, pre, f1


def f1_shift(ref_bp, pre_bp):
    """F1 with a tolerance of one position.  Verbatim from ``src/metrics.py``.

    The paper's headline tables use :func:`f1_strict`; this rule is kept
    because RiNALMo's own paper scores with a one-nucleotide tolerance and
    the two must never be mixed in one column.
    """
    if len(ref_bp) == 0 and len(pre_bp) == 0:
        return 1.0, 1.0, 1.0

    tp1 = 0
    for rbp in ref_bp:
        if (
            rbp in pre_bp
            or [rbp[0], rbp[1] - 1] in pre_bp
            or [rbp[0], rbp[1] + 1] in pre_bp
            or [rbp[0] + 1, rbp[1]] in pre_bp
            or [rbp[0] - 1, rbp[1]] in pre_bp
        ):
            tp1 = tp1 + 1
    tp2 = 0
    for pbp in pre_bp:
        if (
            pbp in ref_bp
            or [pbp[0], pbp[1] - 1] in ref_bp
            or [pbp[0], pbp[1] + 1] in ref_bp
            or [pbp[0] + 1, pbp[1]] in ref_bp
            or [pbp[0] - 1, pbp[1]] in ref_bp
        ):
            tp2 = tp2 + 1

    fn = len(ref_bp) - tp1
    fp = len(pre_bp) - tp1

    tpr = pre = f1 = 0.0
    if tp1 + fn > 0:
        tpr = tp1 / float(tp1 + fn)
    if tp1 + fp > 0:
        pre = tp2 / float(tp1 + fp)
    if tpr + pre > 0:
        f1 = 2 * pre * tpr / (pre + tpr)

    return tpr, pre, f1


def fold2bp(struc, xop="(", xcl=")"):
    """One bracket class of a dot-bracket string to 1-indexed pairs."""
    openxs = []
    bps = []
    if struc.count(xop) != struc.count(xcl):
        return False
    for i, x in enumerate(struc):
        if x == xop:
            openxs.append(i)
        elif x == xcl:
            if len(openxs) > 0:
                bps.append([openxs.pop() + 1, i + 1])
            else:
                return False
    return bps


def dot2bp(struc):
    """Dot-bracket to 1-indexed pair list, as the repository parses it."""
    bp = []
    if not set(struc).issubset(set(["."] + [c for par in MATCHING_BRACKETS for c in par])):
        return False
    for brackets in MATCHING_BRACKETS:
        if brackets[0] in struc:
            bpk = fold2bp(struc, brackets[0], brackets[1])
            if bpk:
                bp = bp + bpk
            else:
                return False
    return list(sorted(bp))


def as_pairs(cell) -> list[list[int]]:
    """A ``base_pairs`` cell to a list of 1-indexed pairs.

    The reference CSVs store JSON; predictions store the same.  Lists are
    returned rather than sets of tuples because :func:`f1_strict` uses ``in``
    against lists, and converting would change its behaviour on duplicates.
    """
    if isinstance(cell, (list, tuple)):
        return [list(p) for p in cell]
    return json.loads(cell)


# --------------------------------------------------------------------------
# Data access
# --------------------------------------------------------------------------

def load_sequences(dataset: str, repo: str = "rna-llm-folding") -> pd.DataFrame:
    """``ArchiveII``, ``PDB-RNA``, ``bpRNA`` or ``RNAstralign``, indexed by id."""
    return pd.read_csv(repo_root(repo) / "data" / f"{dataset}.csv", index_col="id")


def load_splits(dataset: str, variant: str = "", repo: str = "rna-llm-folding") -> pd.DataFrame:
    """Split table.  ``variant`` is ``_kfold`` or ``_famfold`` for ArchiveII."""
    df = pd.read_csv(repo_root(repo) / "data" / f"{dataset}{variant}_splits.csv")
    # sincFold names the column ``fold_number`` where rna-llm-folding names it
    # ``fold``; the contents are byte-identical for ArchiveII.
    return df.rename(columns={"fold_number": "fold"})


def resolve_preds(directory: Path | str) -> Path:
    """The prediction file in ``directory``, whichever of the three names it uses."""
    directory = Path(directory)
    for name in ("preds.csv", "preds_test.csv", "preds_new_test.csv"):
        candidate = directory / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"no prediction file in {directory}")


def load_preds(directory: Path | str) -> pd.DataFrame:
    """Predictions indexed by id."""
    return pd.read_csv(resolve_preds(directory)).set_index("id")


#: Each evaluation setting: how to get its test ids and its training ids.
#: The training rules are read off the run scripts, not off partition names.
SETTINGS = {
    "ArchiveII_kfold": {
        "dataset": "ArchiveII",
        "variant": "_kfold",
        "folds": [0, 1, 2, 3, 4],
        "results": "ArchiveII_kfold",
        # run_archiveii_kfold.py: train = partition != "test", so valid is in.
        "train_rule": "partition != 'test'",
    },
    "ArchiveII_famfold": {
        "dataset": "ArchiveII",
        "variant": "_famfold",
        "folds": FAMFOLDS,
        "results": "ArchiveII_famfold",
        # run_archiveii_famfold.py: same rule, folds are families.
        "train_rule": "partition != 'test'",
    },
    "PDB-RNA": {
        "dataset": "PDB-RNA",
        "variant": "",
        "folds": [None],
        "results": "PDB-RNA",
        # run_pdb-rna.py: train = partition == "train".
        "train_rule": "partition == 'train'",
    },
    "bpRNA_TS0": {
        "dataset": "bpRNA",
        "variant": "",
        "folds": [None],
        "results": "bpRNA",
        # run_bprna.py: train = TR0 concatenated with VL0.
        "train_rule": "partition in ('TR0', 'VL0')",
    },
    "bpRNA_new": {
        "dataset": "bpRNA",
        "variant": "",
        "folds": [None],
        "results": "bpRNA_new",
        # run_bprna-new.py: same weights as the TS0 run, so the same training set.
        "train_rule": "partition in ('TR0', 'VL0')",
    },
    # --- sincFold (Bugnon et al. 2024) -----------------------------------
    #
    # A split file does not fix a training set; the training code does.
    # sincFold's ``train()`` in ``src/sincfold/__init__.py`` calls
    # ``net.fit(train_loader)`` on ``train.csv`` alone and uses the validation
    # loader only through ``net.test(valid_loader)``, to pick the checkpoint
    # with the best validation F1.  Its README passes the valid partition
    # separately with ``--valid-file``.  So sincFold's *supervised* training
    # set is ``partition == 'train'``, where rna-llm-folding's
    # ``run_archiveii_kfold.py`` trains on ``partition != "test"`` and thereby
    # includes valid.
    #
    # The two papers' ArchiveII split files agree row for row on fold,
    # partition and id (the file bytes differ: sincFold names the column
    # ``fold_number`` and writes ``min_train_dist`` differently).  The same
    # split under two different training rules is two different training
    # sets, so the 1-NN run cannot be shared between them, and before this
    # was fixed 391 of ArchiveII's 3,864 test RNAs were served a template
    # that sincFold never trained on.
    #
    # ArchiveII family-wise is not affected: its split file has no valid
    # partition at all, so both rules select the same training set.  That is
    # asserted in the tests rather than assumed here.
    "sincfold_ArchiveII_seqwise": {
        "repo": "sincFold",
        "dataset": "ArchiveII",
        "variant": "",
        "folds": [0, 1, 2, 3, 4],
        "results": None,
        "train_rule": "partition == 'train'",
    },
    "RNAstralign_kfold": {
        "repo": "sincFold",
        "dataset": "RNAstralign",
        "variant": "",
        "folds": [0, 1, 2, 3, 4],
        "results": None,
        "train_rule": "partition == 'train'",
    },
}

#: Settings whose training set is the ``train`` partition alone.  Kept as a
#: set rather than parsed out of ``train_rule`` so that adding a setting with
#: a new rule is a compile-time decision, not a string match.
TRAIN_ONLY = {"sincfold_ArchiveII_seqwise", "RNAstralign_kfold"}


def setting_repo(setting: str) -> str:
    return SETTINGS[setting].get("repo", "rna-llm-folding")


def split_ids(setting: str, fold=None) -> tuple[list[str], list[str]]:
    """``(test_ids, train_ids)`` for one fold of one setting.

    The training rule comes from the run script, never from the partition
    names alone.  For the two bpRNA settings the training set is ``TR0``
    together with ``VL0``; for rna-llm-folding's ArchiveII cross-validations
    it is everything in the fold that is not ``test``, which includes
    ``valid``; for sincFold's it is the ``train`` partition alone, because
    that is what its ``train()`` fits on.
    """
    cfg = SETTINGS[setting]
    sp = load_splits(cfg["dataset"], cfg["variant"], setting_repo(setting))
    if setting in ("ArchiveII_kfold", "ArchiveII_famfold",
                   "RNAstralign_kfold", "sincfold_ArchiveII_seqwise"):
        g = sp[sp.fold == fold]
        test = g[g.partition == "test"].id.tolist()
        if setting in TRAIN_ONLY:
            train = g[g.partition == "train"].id.tolist()
        else:
            train = g[g.partition != "test"].id.tolist()
    elif setting == "PDB-RNA":
        test = sp[sp.partition == "test"].id.tolist()
        train = sp[sp.partition == "train"].id.tolist()
    elif setting == "bpRNA_TS0":
        test = sp[sp.partition == "TS0"].id.tolist()
        train = sp[sp.partition.isin(["TR0", "VL0"])].id.tolist()
    elif setting == "bpRNA_new":
        test = sp[sp.partition == "new"].id.tolist()
        train = sp[sp.partition.isin(["TR0", "VL0"])].id.tolist()
    else:  # pragma: no cover - SETTINGS is exhaustive
        raise ValueError(setting)
    return test, train


def preds_dir(setting: str, llm: str, fold=None) -> Path:
    cfg = SETTINGS[setting]
    base = repo_root() / "results" / cfg["results"] / llm
    return base if fold is None else base / str(fold)


def check_row_order(setting: str, llm: str, fold, test_ids: Sequence[str]) -> dict:
    """Would the published positional zip have given the same pairing?

    Returns the id and sequence agreement between the reference rows in split
    order and the prediction rows in file order.  This is the check the
    published notebook does not do; reporting it is how the audit avoids
    inheriting an untested assumption.
    """
    p = pd.read_csv(resolve_preds(preds_dir(setting, llm, fold)))
    pred_ids = p.id.tolist()
    same_order = list(test_ids) == pred_ids
    same_set = set(test_ids) == set(pred_ids)
    n_diff = sum(1 for a, b in zip(test_ids, pred_ids) if a != b)
    return {
        "setting": setting,
        "llm": llm,
        "fold": "" if fold is None else fold,
        "n_test": len(test_ids),
        "n_pred": len(pred_ids),
        "same_order": same_order,
        "same_id_set": same_set,
        "n_positions_differ": n_diff,
    }


def score_setting(setting: str, llm: str, rule=f1_strict) -> pd.DataFrame:
    """Per-sequence scores for one method in one setting, joined on id.

    Returns one row per test RNA with ``id``, ``fold``, ``family``, ``len``,
    ``f1``, ``precision``, ``recall``.  The join is on id; the sequence is
    checked as well, so a reused id cannot silently pair the wrong rows.
    """
    cfg = SETTINGS[setting]
    ref = load_sequences(cfg["dataset"])
    rows = []
    for fold in cfg["folds"]:
        test_ids, _ = split_ids(setting, fold)
        preds = load_preds(preds_dir(setting, llm, fold))
        for rid in test_ids:
            r = ref.loc[rid]
            p = preds.loc[rid]
            if r.sequence != p.sequence:
                raise ValueError(f"sequence disagrees for {rid} in {setting}/{llm}")
            recall, precision, f1 = rule(as_pairs(r.base_pairs), as_pairs(p.base_pairs))
            rows.append({
                "id": rid,
                "fold": "" if fold is None else fold,
                "family": rid.split("_")[0],
                "len": len(r.sequence),
                "f1": f1,
                "precision": precision,
                "recall": recall,
            })
    return pd.DataFrame(rows)
