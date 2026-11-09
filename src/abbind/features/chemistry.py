"""Amino-acid scales shared by the mutation-list blocks.

Kyte-Doolittle hydropathy, Zamyatnin volumes, net charge at pH 7.4, BLOSUM62.
"""
from __future__ import annotations

import numpy as np

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"

HYDROPATHY = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5,
    "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8,
    "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}
VOLUME = {
    "A": 88.6, "R": 173.4, "N": 114.1, "D": 111.1, "C": 108.5, "Q": 143.8,
    "E": 138.4, "G": 60.1, "H": 153.2, "I": 166.7, "L": 166.7, "K": 168.6,
    "M": 162.9, "F": 189.9, "P": 112.7, "S": 89.0, "T": 116.1, "W": 227.8,
    "Y": 193.6, "V": 140.0,
}
# Histidine is given 0.1 rather than 0 or 1: its side chain sits near
# physiological pH, so it is partially protonated rather than either/or.
CHARGE = {"D": -1.0, "E": -1.0, "K": 1.0, "R": 1.0, "H": 0.1}

# Signed terms depend on the direction of the substitution and so negate when
# the direction flips; indicator terms are symmetric or swap in pairs.
SIGNED = ("d_hydropathy", "d_volume", "d_charge")
INDICATOR = (
    "charge_reversal", "to_glycine", "from_glycine", "to_proline",
    "from_proline", "to_cysteine", "from_cysteine",
)


def _blosum62() -> np.ndarray:
    from Bio.Align import substitution_matrices

    matrix = substitution_matrices.load("BLOSUM62")
    table = np.zeros((20, 20), dtype=float)
    for i, a in enumerate(AMINO_ACIDS):
        for j, b in enumerate(AMINO_ACIDS):
            table[i, j] = matrix[a, b]
    return table


BLOSUM62 = _blosum62()
_INDEX = {a: i for i, a in enumerate(AMINO_ACIDS)}


def per_mutation_terms(frm: str, to: str) -> dict[str, float]:
    """Chemistry of one substitution.

    Glycine, proline and cysteine get their own indicators: each is a structural
    event (flexibility, a backbone kink, a disulphide) rather than a step along
    a scale.
    """
    charge_from, charge_to = CHARGE.get(frm, 0.0), CHARGE.get(to, 0.0)
    terms = {
        "blosum62": float(BLOSUM62[_INDEX[frm], _INDEX[to]]),
        "d_hydropathy": HYDROPATHY[to] - HYDROPATHY[frm],
        "d_volume": VOLUME[to] - VOLUME[frm],
        "d_charge": charge_to - charge_from,
        "charge_reversal": float(np.sign(charge_from) * np.sign(charge_to) < 0),
    }
    for name, letter in (("glycine", "G"), ("proline", "P"), ("cysteine", "C")):
        terms[f"to_{name}"] = float(to == letter)
        terms[f"from_{name}"] = float(frm == letter)
    return terms


def aggregate(values: np.ndarray, how: str) -> float:
    """Collapse per-mutation values for one variant.

    ``absmax`` keeps the largest-magnitude term's sign, so one drastic
    substitution stays visible among mild ones that a sum would cancel.
    """
    if values.size == 0:
        return 0.0
    if how == "sum":
        return float(values.sum())
    if how == "mean":
        return float(values.mean())
    if how == "absmax":
        return float(values[np.argmax(np.abs(values))])
    raise ValueError(f"unknown aggregation {how!r}")
