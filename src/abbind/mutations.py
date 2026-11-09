"""The mutation token and the statistics built from it. No model, no torch.

Everything here is pure string and array work. It lives apart from
:mod:`abbind.plm` so that the feature and split layers, which only need to read
a mutation token, do not import a deep-learning stack to do it.
"""
from __future__ import annotations

import numpy as np

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
_AA_INDEX = {a: i for i, a in enumerate(AMINO_ACIDS)}


def parse_tokens(muts: str) -> list[tuple[str, int, str, str]]:
    """Split a ``;``-joined mutation string into ``(chain, pos, from, to)``."""
    if not muts:
        return []
    out = []
    for token in muts.split(";"):
        chain, position, change = token.split(":")
        frm, to = change.split(">")
        out.append((chain, int(position), frm, to))
    return out


def llr_per_mutation(muts: str, lp_heavy: np.ndarray, lp_light: np.ndarray) -> np.ndarray:
    """Per-mutation log-likelihood ratios, via the wild-type marginal.

    The tables are the reference sequence's, so one pass serves all its variants.
    """
    values = []
    for chain, position, frm, to in parse_tokens(muts):
        table = lp_heavy if chain == "H" else lp_light
        if not 0 <= position < len(table):
            raise IndexError(f"position {position} outside the scored {chain} chain")
        values.append(float(table[position, _AA_INDEX[to]] - table[position, _AA_INDEX[frm]]))
    return np.asarray(values, dtype=float)


def aggregate_llr(values: np.ndarray) -> dict[str, float]:
    """Collapse per-mutation LLRs to the fixed columns both datasets share.

    ``absmax`` keeps the sign of the largest-magnitude value: the most surprising
    substitution, which a sum over many mutations hides.
    """
    if values.size == 0:
        return dict.fromkeys(("llr_sum", "llr_mean", "llr_min", "llr_max", "llr_absmax"), 0.0)
    return {
        "llr_sum": float(values.sum()),
        "llr_mean": float(values.mean()),
        "llr_min": float(values.min()),
        "llr_max": float(values.max()),
        "llr_absmax": float(values[np.argmax(np.abs(values))]),
    }
