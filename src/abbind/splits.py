"""The rung ladder.

R1 random (control, never tuned on) · R2 unseen mutation combination (the only
tuning rung) · R3 unseen order (extrapolation) · R5a leave-one-system-out, n=7
(the science metric) · R5b leave-one-antigen-out, n=6 · R5+k transfer with k
adapted rows · R6 = R5+0.

R4 is not a rung: every feature is byte-identical across the AbBiBench subtype
split, so its score is pinned at Spearman(H1,H3)=0.2077, a data ceiling.
"""
from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd

from abbind.mutations import parse_tokens


def _as_array(values) -> np.ndarray:
    return np.asarray(values)


def random_split(n: int, folds: int, seed: int) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """R1. Rows assigned to folds at random."""
    rng = np.random.default_rng(seed)
    assignment = rng.permutation(n) % folds
    for fold in range(folds):
        test = np.flatnonzero(assignment == fold)
        yield np.flatnonzero(assignment != fold), test


def position_set(muts: str) -> frozenset:
    """The set of mutated (chain, position) pairs, ignoring which residue."""
    return frozenset((chain, position) for chain, position, _, _ in parse_tokens(muts))


def combination_key(muts: str) -> str:
    """A canonical, process-stable name for one mutated-position combination.

    Built as text rather than with ``hash()``: Python salts string hashing per
    process, so a hash-keyed fold assignment silently differs between runs of
    the same seed.
    """
    return ";".join(f"{chain}:{position}"
                    for chain, position in sorted(position_set(muts)))


def unseen_combination_split(muts, folds: int, seed: int) -> Iterator:
    """R2. Whole mutation-position combinations are held out.

    Grouping on the position set, not the full variant, leaves single positions
    in training: the sites are known, the combination is new.
    """
    keys = [combination_key(m) for m in muts]
    unique = sorted(set(keys))
    rng = np.random.default_rng(seed)
    assignment = dict(zip(unique, rng.permutation(len(unique)) % folds, strict=True))
    fold_of = np.array([assignment[k] for k in keys])
    for fold in range(folds):
        yield np.flatnonzero(fold_of != fold), np.flatnonzero(fold_of == fold)


def order_thresholds(n_mut, systems, quantile: float = 0.5,
                     min_train: int = 100, min_test: int = 50) -> dict:
    """Per-system mutation-count thresholds for R3, and who qualifies.

    A single global threshold let a library whose variants stop at three
    mutations supply training rows and no test rows at all, so most of R3's
    training set came from systems it could never be scored on. A system that
    cannot supply both sides is excluded from the rung outright.
    """
    counts = _as_array(n_mut)
    labels = _as_array(systems)
    out = {}
    for name in sorted(pd.unique(labels)):
        own = counts[labels == name]
        threshold = int(np.quantile(own, quantile))
        if (own <= threshold).sum() >= min_train and (own > threshold).sum() >= min_test:
            out[str(name)] = threshold
    return out


def unseen_order_split(n_mut, systems, thresholds: dict) -> tuple[np.ndarray, np.ndarray]:
    """R3. Each qualifying system trains on its own low-order variants.

    One split, not a cross-validation: there is one direction to extrapolate in.
    Rows from a system with no threshold appear on neither side, so a library
    that cannot be tested cannot quietly become the training set either.
    """
    counts = _as_array(n_mut)
    labels = _as_array(systems)
    limit = np.array([thresholds.get(str(name), -1) for name in labels])
    eligible = limit >= 0
    return (np.flatnonzero(eligible & (counts <= limit)),
            np.flatnonzero(eligible & (counts > limit)))


def leave_one_group_out(groups) -> Iterator[tuple[np.ndarray, np.ndarray, object]]:
    """R5a / R5b. One fold per group, yielding the held-out group's name too.

    The metric table is keyed by that name, so a fold must stay traceable to its
    complex.
    """
    labels = _as_array(groups)
    for name in sorted(pd.unique(labels)):
        test = np.flatnonzero(labels == name)
        yield np.flatnonzero(labels != name), test, name


def transfer_split(target_groups, k: int, seed: int) -> Iterator:
    """R5+k. Per held-out complex, ``k`` of its rows join training.

    Adaptation rows leave the test set, so it shrinks as ``k`` grows and the
    top-k threshold is ``>= 20 + k``. Spending them twice would inflate every
    transfer number.
    """
    labels = _as_array(target_groups)
    rng = np.random.default_rng(seed)
    for name in sorted(pd.unique(labels)):
        held = np.flatnonzero(labels == name)
        if len(held) <= k:
            continue
        adapt = rng.choice(held, size=k, replace=False) if k else np.array([], dtype=int)
        test = np.setdiff1d(held, adapt)
        yield adapt, test, name


def assert_disjoint(train: np.ndarray, test: np.ndarray) -> None:
    """A split that shares a row between train and test is not a split."""
    overlap = np.intersect1d(train, test)
    if overlap.size:
        raise AssertionError(f"{overlap.size} row(s) appear in both train and test")
