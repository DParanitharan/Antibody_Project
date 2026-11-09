"""Block 1: substitution identity. What changed into what, and how drastic."""
from __future__ import annotations

import numpy as np
import pandas as pd

from abbind.features.chemistry import INDICATOR, SIGNED, aggregate, per_mutation_terms
from abbind.mutations import parse_tokens

COLUMNS = (
    tuple(f"blosum62_{how}" for how in ("sum", "mean", "absmax"))
    + tuple(f"{term}_{how}" for term in SIGNED for how in ("sum", "mean", "absmax"))
    + tuple(f"{term}_{how}" for term in INDICATOR for how in ("sum", "mean"))
)


def build(muts: pd.Series) -> pd.DataFrame:
    """Block-1 columns, one row per variant, in the fixed order of ``COLUMNS``."""
    rows = []
    for tokens in muts:
        terms = [per_mutation_terms(frm, to) for _, _, frm, to in parse_tokens(tokens)]
        stacked = {
            name: np.array([t[name] for t in terms], dtype=float)
            for name in ("blosum62", *SIGNED, *INDICATOR)
        } if terms else {
            name: np.array([], dtype=float)
            for name in ("blosum62", *SIGNED, *INDICATOR)
        }
        row = {
            f"blosum62_{how}": aggregate(stacked["blosum62"], how)
            for how in ("sum", "mean", "absmax")
        }
        row.update({
            f"{term}_{how}": aggregate(stacked[term], how)
            for term in SIGNED for how in ("sum", "mean", "absmax")
        })
        row.update({
            f"{term}_{how}": aggregate(stacked[term], how)
            for term in INDICATOR for how in ("sum", "mean")
        })
        rows.append(row)
    return pd.DataFrame(rows, columns=list(COLUMNS))
