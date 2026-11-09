"""Combines feature blocks into named arms.

Every arm exists with and without the likelihood block: that is the
pre-registered two-way zero-shot ablation. CDR membership is A*STAR-only, so it
is an ablation inside E2; paratope contacts exist on both sides.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TABULAR_BLOCKS = ("substitution", "composition", "contacts", "cdr")
LIKELIHOOD_BLOCK = "likelihood"
EMBEDDING_BLOCK = "embedding"


def arms(embedding_reductions=("local_delta",), include_cdr: bool = True,
         base_blocks=None) -> dict[str, list[str]]:
    """Named feature spaces, each a list of block names.

    ``tabular`` is the interpretable base; every other arm is it plus one or
    both representations under test. ``base_blocks`` replaces that base where
    part of it is undefined: the antigen-side arm has no contacts and no CDRs.
    """
    if base_blocks is not None:
        base = list(base_blocks)
    else:
        base = ["substitution", "composition", "contacts"] + (["cdr"] if include_cdr else [])
    out = {
        "tabular": list(base),
        "tabular+llr": [*base, LIKELIHOOD_BLOCK],
        "llr_only": [LIKELIHOOD_BLOCK],
    }
    for reduction in embedding_reductions:
        key = f"emb:{reduction}"
        out[f"tabular+{key}"] = [*base, f"{EMBEDDING_BLOCK}:{reduction}"]
        out[f"tabular+llr+{key}"] = [*base, LIKELIHOOD_BLOCK, f"{EMBEDDING_BLOCK}:{reduction}"]
        out[f"{key}_only"] = [f"{EMBEDDING_BLOCK}:{reduction}"]
    return out


def combine(blocks: dict[str, pd.DataFrame], wanted) -> pd.DataFrame:
    """Concatenate the requested blocks, in a fixed column order.

    Transfer needs column j to mean the same thing on both sides: a silently
    reordered matrix gives a wrong model without failing.
    """
    missing = [name for name in wanted if name not in blocks]
    if missing:
        raise KeyError(f"blocks not built: {missing}; have {sorted(blocks)}")
    parts = [blocks[name] for name in wanted]
    frame = pd.concat(parts, axis=1)
    if frame.columns.duplicated().any():
        duplicated = frame.columns[frame.columns.duplicated()].tolist()
        raise ValueError(f"duplicate feature columns across blocks: {duplicated}")
    return frame


def drop_constant(frame: pd.DataFrame, groups) -> tuple[pd.DataFrame, list[str]]:
    """Remove columns that never vary within any group, and name them.

    They cannot move a within-group ranking, and a tree model drops them
    silently while still reporting a plausible number.
    """
    groups = np.asarray(groups)
    varies = np.zeros(frame.shape[1], dtype=bool)
    for name in np.unique(groups):
        part = frame.to_numpy(dtype=float)[groups == name]
        if len(part) < 2:
            continue
        varies |= np.nanstd(part, axis=0) > 1e-12
    dropped = frame.columns[~varies].tolist()
    return frame.loc[:, varies], dropped


def impute(frame: pd.DataFrame, statistics: dict[str, float] | None = None
           ) -> tuple[pd.DataFrame, dict[str, float], pd.DataFrame]:
    """-> (filled, statistics, report). Every fill is counted and flagged.

    ``statistics`` is fitted on training rows and passed back for the test rows,
    so a fill value never comes from held-out data. Each affected column gains a
    ``<name>__missing`` indicator, keeping "not computed" distinct from a value.
    """
    out = frame.replace([np.inf, -np.inf], np.nan)
    missing = out.isna()
    counts = missing.sum()
    affected = counts[counts > 0].index.tolist()
    if statistics is None:
        statistics = {c: float(out[c].median()) for c in affected}
        statistics = {c: (v if v == v else 0.0) for c, v in statistics.items()}
    for column in affected:
        out[column] = out[column].fillna(statistics.get(column, 0.0))
        out[f"{column}__missing"] = missing[column].astype(float)
    remaining = out.isna().sum().sum()
    if remaining:
        raise ValueError(f"{remaining} values still missing after imputation")
    report = pd.DataFrame({
        "column": affected,
        "n_missing": [int(counts[c]) for c in affected],
        "fill_value": [statistics.get(c, 0.0) for c in affected],
    })
    return out, statistics, report
