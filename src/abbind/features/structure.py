"""Block 2: structural context.

Paratope contacts exist on both datasets and vary within complex, so this block
crosses the transfer boundary. CDR membership needs annotation only A*STAR has.

Frame: positions are 0-based, as are ``VH_Pos``/``VL_Pos`` (inclusive). Skipping
the loader's conversion overstates CDR membership as 65.6% against 56.9%.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from abbind.mutations import parse_tokens

REGIONS = ("CDRH1", "CDRH2", "CDRH3", "CDRL1", "CDRL2", "CDRL3", "FR")
CDR_COLUMNS = tuple(f"n_{region}" for region in REGIONS)
CONTACT_COLUMNS = ("n_contact", "frac_contact", "any_contact", "min_dist_to_contact")


def region_of(chain: str, position: int, heavy_cdr, light_cdr) -> str:
    """Which region a 0-based position falls in. Ranges are inclusive."""
    ranges = heavy_cdr if chain == "H" else light_cdr
    for index, (start, end) in enumerate(ranges, start=1):
        if start <= position <= end:
            return f"CDR{chain}{index}"
    return "FR"


def cdr_counts(frame: pd.DataFrame) -> pd.DataFrame:
    """Per-variant counts of mutations by region. A*STAR only.

    Counts subsume set membership, and the set varies in 10 of the 11 deep
    structures where a binary any-CDR flag varies in only 8.
    """
    rows = []
    for _, record in frame.iterrows():
        counts = dict.fromkeys(REGIONS, 0)
        for chain, position, _, _ in parse_tokens(record["muts"]):
            counts[region_of(chain, position, record["vh_cdr"], record["vl_cdr"])] += 1
        rows.append({f"n_{region}": counts[region] for region in REGIONS})
    return pd.DataFrame(rows, columns=list(CDR_COLUMNS))


def cdr_set(frame: pd.DataFrame) -> pd.Series:
    """The set of regions hit, as a sortable label. For the variation audit.

    That audit is the point: ``3l5x``, the third-deepest structure, takes one
    value across all 35 rows, so it has no usable block-2 feature at all.
    """
    labels = []
    for _, record in frame.iterrows():
        hit = {
            region_of(chain, position, record["vh_cdr"], record["vl_cdr"])
            for chain, position, _, _ in parse_tokens(record["muts"])
        }
        labels.append("|".join(sorted(hit)))
    return pd.Series(labels, index=frame.index, name="cdr_set")


def contact_features(muts: pd.Series, contacts: dict[str, set[int]]) -> pd.DataFrame:
    """Per-variant paratope-contact features.

    ``contacts`` maps chain to the 0-based indices of residues touching the
    antigen. ``min_dist_to_contact`` is sequence distance, not spatial: a
    mutation two residues from a contact can reposition it, one sixty away cannot.
    """
    rows = []
    for tokens in muts:
        parsed = parse_tokens(tokens)
        flags, distances = [], []
        for chain, position, _, _ in parsed:
            targets = contacts.get(chain, set())
            flags.append(position in targets)
            distances.append(
                min((abs(position - t) for t in targets), default=np.nan)
            )
        n = len(parsed)
        finite = [d for d in distances if d == d]
        rows.append({
            "n_contact": float(sum(flags)),
            "frac_contact": float(sum(flags) / n) if n else 0.0,
            "any_contact": float(any(flags)),
            "min_dist_to_contact": float(min(finite)) if finite else np.nan,
        })
    return pd.DataFrame(rows, columns=list(CONTACT_COLUMNS))
