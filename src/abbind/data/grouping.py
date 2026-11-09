"""Grouping keys, computed from sequence. A*STAR ships no cluster column.

This sets the primary metric's sample size: 10 units by structure, 7 by
(antigen, antibody) system. Similarity is k-mer Jaccard, which is
shift-invariant --- a positional measure scores the known ``1bj1``/``1cz8``
duplicate at 0.72 and would keep it as two independent folds.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd


def kmers(sequence: str, k: int) -> set[str]:
    return {sequence[i:i + k] for i in range(len(sequence) - k + 1)}


def jaccard(left: str, right: str, k: int) -> float:
    a, b = kmers(left, k), kmers(right, k)
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def _single_linkage(labels: list[str], linked) -> dict[str, int]:
    """Transitively close a set of linked pairs into group ids.

    Single linkage, not average: two entries for one system must land together
    even when a third member resembles only one of them.
    """
    parent = {label: label for label in labels}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for left, right in linked:
        a, b = find(left), find(right)
        if a != b:
            parent[a] = b
    roots = {}
    return {label: roots.setdefault(find(label), len(roots)) for label in labels}


def cluster(sequences: dict[str, str], k: int, threshold: float) -> dict[str, int]:
    """Group ids for ``{name: sequence}`` at a k-mer Jaccard threshold."""
    names = sorted(sequences)
    linked = [
        (left, right)
        for left, right in itertools.combinations(names, 2)
        if jaccard(sequences[left], sequences[right], k) >= threshold
    ]
    return _single_linkage(names, linked)


def similarity_matrix(sequences: dict[str, str], k: int) -> pd.DataFrame:
    """Full pairwise Jaccard, for the EDA figure and for auditing a threshold."""
    names = sorted(sequences)
    values = np.eye(len(names))
    for i, j in itertools.combinations(range(len(names)), 2):
        values[i, j] = values[j, i] = jaccard(sequences[names[i]], sequences[names[j]], k)
    return pd.DataFrame(values, index=names, columns=names)


def duplicate_measurement_tables(resolved: pd.DataFrame,
                                 threshold: float = 0.80) -> list[tuple[str, str]]:
    """Structure pairs that are one measurement table entered twice.

    Sequence similarity cannot find these: ``1mhp``/``2b2x`` share 93% of
    distinct affinity values at heavy-chain Jaccard 0.393. Calibration here:
    unrelated 0%, same antigen different antibody 4%, known duplicate 68%.
    """
    values = {
        str(pdb): group["pkd"].round(6).value_counts()
        for pdb, group in resolved.groupby("pdb")
    }
    pairs = []
    for left, right in itertools.combinations(sorted(values), 2):
        a, b = values[left], values[right]
        shared = set(a.index) & set(b.index)
        if not len(a) or not len(b):
            continue
        overlap = len(shared) / min(len(a), len(b))
        if overlap >= threshold:
            pairs.append((left, right))
    return pairs


def astar_groups(resolved: pd.DataFrame, k: int = 5, threshold: float = 0.80,
                 label_overlap_threshold: float = 0.80) -> pd.DataFrame:
    """Antibody, antigen and system group ids per structure.

    R5b leaves out ``antigen_group``; R5a leaves out ``system_group``, which
    needs same antibody and same antigen (``3se8``/``3se9`` are two antibodies
    against one antigen: two systems, one antigen group), plus any pair the
    labels expose as one duplicated measurement table.
    """
    per_structure = resolved.groupby("pdb").first()
    heavy = {str(i): row.vh_wt for i, row in per_structure.iterrows()}
    light = {str(i): row.vl_wt for i, row in per_structure.iterrows()}
    antigen = {str(i): row.epitope_seq for i, row in per_structure.iterrows()}

    names = sorted(heavy)
    antibody_linked = [
        (a, b) for a, b in itertools.combinations(names, 2)
        if max(jaccard(heavy[a], heavy[b], k), jaccard(light[a], light[b], k)) >= threshold
    ]
    antigen_linked = [
        (a, b) for a, b in itertools.combinations(names, 2)
        if jaccard(antigen[a], antigen[b], k) >= threshold
    ]
    same_system = sorted(set(antibody_linked) & set(antigen_linked))
    duplicated = duplicate_measurement_tables(resolved, label_overlap_threshold)

    antibody_group = _single_linkage(names, antibody_linked)
    antigen_group = _single_linkage(names, antigen_linked)
    system_group = _single_linkage(names, same_system + duplicated)

    return pd.DataFrame({
        "pdb": names,
        "antibody_group": [antibody_group[n] for n in names],
        "antigen_group": [antigen_group[n] for n in names],
        "system_group": [system_group[n] for n in names],
    })


def assert_no_group_straddles_folds(groups, folds) -> None:
    """Runtime check that a split respects the grouping.

    Leakage by homology is silent: the model scores well and nothing fails.
    """
    frame = pd.DataFrame({"group": list(groups), "fold": list(folds)})
    spread = frame.groupby("group")["fold"].nunique()
    bad = spread[spread > 1]
    if len(bad):
        raise AssertionError(
            f"{len(bad)} group(s) appear in more than one fold, so the split leaks: "
            f"{bad.to_dict()}"
        )
