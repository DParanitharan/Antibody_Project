"""Block 4: composition. How many changes and how they are spaced.

``n_mut`` is constant within 15 of 24 structures, so it is dead for ranking in
most complexes. Chain indicators are off by default: each AbBiBench library
varies exactly one chain, making the indicator the system label (ratios 12.47
and 5.99).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from abbind.mutations import parse_tokens

BASE_COLUMNS = (
    "n_mut", "n_mut_H", "n_mut_L", "span", "mean_gap", "min_gap", "n_chains",
)
CHAIN_INDICATOR_COLUMNS = ("has_H", "has_L")


def build(muts: pd.Series, include_chain_indicators: bool = False) -> pd.DataFrame:
    """Block-4 columns, one row per variant.

    ``span``, ``mean_gap`` and ``min_gap`` describe spacing: two mutations three
    residues apart can interact through one loop, two sixty apart cannot. All
    three are zero for a single mutation, which has no spacing.
    """
    rows = []
    for tokens in muts:
        parsed = parse_tokens(tokens)
        heavy = [p for c, p, _, _ in parsed if c == "H"]
        light = [p for c, p, _, _ in parsed if c == "L"]
        gaps = []
        for positions in (sorted(heavy), sorted(light)):
            gaps.extend(np.diff(positions).tolist())
        all_positions = heavy + light
        row = {
            "n_mut": float(len(parsed)),
            "n_mut_H": float(len(heavy)),
            "n_mut_L": float(len(light)),
            "span": float(max(all_positions) - min(all_positions)) if all_positions else 0.0,
            "mean_gap": float(np.mean(gaps)) if gaps else 0.0,
            "min_gap": float(np.min(gaps)) if gaps else 0.0,
            "n_chains": float(bool(heavy) + bool(light)),
        }
        if include_chain_indicators:
            row["has_H"] = float(bool(heavy))
            row["has_L"] = float(bool(light))
        rows.append(row)
    columns = list(BASE_COLUMNS) + (
        list(CHAIN_INDICATOR_COLUMNS) if include_chain_indicators else []
    )
    return pd.DataFrame(rows, columns=columns)


def leakage_probe(features: pd.DataFrame, systems: pd.Series) -> pd.DataFrame:
    """Between-system against within-system spread, per feature.

    A high ratio means the feature mostly says which system this is --- the
    worst thing a model meant for unseen complexes can learn, and invisible in
    the score.
    """
    grouped = features.groupby(systems.to_numpy())
    between = grouped.mean().std(ddof=1)
    within = grouped.std(ddof=1).mean()
    ratio = (between / within.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)
    return (
        pd.DataFrame({"between_sd": between, "within_sd": within, "ratio": ratio})
        .sort_values("ratio", ascending=False)
    )
