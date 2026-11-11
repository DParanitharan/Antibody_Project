"""A*STAR mutation-scanning loader.

Four undocumented but load-bearing properties of the file, each asserted at
runtime:

1. ``Condition`` comma-separates mutations; wild-type rows hold ``WT``.
2. A token's chain letter is that row's own ``Hchain``/``Lchain``, not ``H``/``L``.
3. ``Condition`` positions are 1-based into ``VH_Seq``/``VL_Seq``, which hold the
   mutant, so ``seq[pos - 1] == to``.
4. ``VH_Pos``/``VL_Pos`` are 0-based inclusive CDR slices, one frame off from (3).
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from abbind import paths

_TOKEN = re.compile(r"^(?P<chain>[A-Za-z0-9]+):(?P<frm>[A-Z])(?P<pos>\d+)(?P<to>[A-Z])$")
_WT = "WT"
EXPECTED_COLUMNS = [
    "ID", "PDB", "Condition", "Affinity", "VH_Seq", "VL_Seq", "Epitope_Seq",
    "VH_Pos", "VL_Pos", "Epitope_Pos", "Hchain", "Lchain", "antigen_chain",
    "Heavy_True_Epitopes_Pos", "Light_True_Epitopes_Pos",
]


@dataclass(frozen=True)
class Mutation:
    """One change in 0-based sequence coordinates. `chain` is `H` or `L`."""

    chain: str
    pos: int
    frm: str
    to: str

    def token(self) -> str:
        """`H:96:A>V`, the shared cross-dataset mutation token."""
        return f"{self.chain}:{self.pos}:{self.frm}>{self.to}"


def parse_condition(condition: str) -> list[tuple[str, str, int, str]]:
    """`Condition` cell -> [(chain_letter, from, 1-based pos, to)]."""
    out = []
    for raw in condition.split(","):
        match = _TOKEN.match(raw.strip())
        if match is None:
            raise ValueError(f"unparseable mutation token {raw!r} in {condition!r}")
        out.append((match["chain"], match["frm"], int(match["pos"]), match["to"]))
    return out


def side_of(chain: str, row: pd.Series) -> str:
    """`H`, `L`, `Ag` or `?` for a chain letter, using this row's own mapping."""
    if chain == row["Hchain"]:
        return "H"
    if chain == row["Lchain"]:
        return "L"
    if chain in str(row["antigen_chain"]).split(","):
        return "Ag"
    return "?"


def variable_domain_end(cdr_ranges: list[tuple[int, int]], length: int,
                        fr4_length: int) -> int:
    """Index one past the variable domain: end of CDR3 plus framework 4."""
    return min(cdr_ranges[-1][1] + 1 + fr4_length, length)


def load_raw(path=None) -> pd.DataFrame:
    """Read the workbook; raise if the schema or affinity range is unexpected."""
    path = path or paths.ASTAR_XLSX
    table = pd.read_excel(path)
    if list(table.columns) != EXPECTED_COLUMNS:
        raise ValueError(f"{path}: unexpected columns {list(table.columns)}")
    if not (table["Affinity"] > 0).all():
        raise ValueError("Affinity must be strictly positive molar to take a logarithm")
    return table


def _sides_per_row(mutants: pd.DataFrame) -> list[set[str]]:
    return [
        {side_of(chain, row) for chain, *_ in parse_condition(row["Condition"])}
        for _, row in mutants.iterrows()
    ]


def antibody_side(table: pd.DataFrame, quarantine=()) -> pd.DataFrame:
    """Rows whose every mutation is on the antibody. Mixed rows are dropped."""
    mutants = table[table["Condition"].str.upper() != _WT].copy()
    keep = [s <= {"H", "L"} for s in _sides_per_row(mutants)]
    out = mutants.loc[keep].copy()
    return out[~out["PDB"].isin(set(quarantine))].copy()


def antigen_side(table: pd.DataFrame) -> pd.DataFrame:
    """Rows whose every mutation is on the antigen."""
    mutants = table[table["Condition"].str.upper() != _WT].copy()
    return mutants.loc[[s == {"Ag"} for s in _sides_per_row(mutants)]].copy()


def _resolve_antigen_row(row: pd.Series) -> dict:
    """Parse one antigen-side row against ``Epitope_Seq``.

    Same frame as the antibody side: all 528 antigen tokens match the mutant
    residue at ``pos - 1`` and none the wild type, so the column stores the mutant.
    """
    sequence = row["Epitope_Seq"]
    if not isinstance(sequence, str) or not sequence:
        raise ValueError(f"{row['PDB']} {row['Condition']}: no epitope sequence")
    wild = list(sequence)
    mutations = []
    for _, frm, pos1, to in parse_condition(row["Condition"]):
        index = pos1 - 1
        if not 0 <= index < len(sequence):
            raise ValueError(
                f"{row['PDB']} {row['Condition']}: position {pos1} outside the epitope"
            )
        if sequence[index] != to:
            raise ValueError(
                f"{row['PDB']} {row['Condition']}: expected {to!r} at 0-based {index}, "
                f"found {sequence[index]!r}"
            )
        wild[index] = frm
        mutations.append(Mutation("Ag", index, frm, to))
    return {
        "pdb": row["PDB"],
        "condition": row["Condition"],
        "pkd": -np.log10(row["Affinity"]),
        "affinity_molar": row["Affinity"],
        "n_mut": len(mutations),
        "muts": ";".join(m.token() for m in mutations),
        "antigen_mut": sequence,
        "antigen_wt": "".join(wild),
        "vh_seq": row["VH_Seq"],
        "vl_seq": row["VL_Seq"],
        "hchain": row["Hchain"],
        "lchain": row["Lchain"],
        "antigen_chain": row["antigen_chain"],
    }


def resolve_antigen(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """-> (resolved, rejected) for the antigen-side arm."""
    kept, rejected = [], []
    for _, row in frame.iterrows():
        try:
            kept.append(_resolve_antigen_row(row))
        except ValueError as error:
            rejected.append({"pdb": row["PDB"], "condition": row["Condition"],
                             "reason": str(error)})
    resolved = pd.DataFrame(kept)
    if not resolved.empty:
        counts = resolved.groupby("pdb")["antigen_wt"].nunique()
        bad = counts[counts > 1]
        if len(bad):
            raise ValueError(f"more than one reconstructed antigen wild type:\n{bad}")
    return resolved, pd.DataFrame(rejected, columns=["pdb", "condition", "reason"])


def _resolve_row(row: pd.Series, fr4_length: int) -> dict:
    """Parse one antibody-side row; asserts property 3 for every token."""
    vh, vl = row["VH_Seq"], row["VL_Seq"]
    vh_cdr = ast.literal_eval(row["VH_Pos"])
    vl_cdr = ast.literal_eval(row["VL_Pos"])
    h_end = variable_domain_end(vh_cdr, len(vh), fr4_length)
    l_end = variable_domain_end(vl_cdr, len(vl), fr4_length)

    wt_h, wt_l = list(vh), list(vl)
    mutations, outside = [], 0
    for chain_letter, frm, pos1, to in parse_condition(row["Condition"]):
        chain = side_of(chain_letter, row)
        sequence = vh if chain == "H" else vl
        index = pos1 - 1
        if not 0 <= index < len(sequence):
            raise ValueError(f"{row['PDB']} {row['Condition']}: position {pos1} out of range")
        if sequence[index] != to:
            raise ValueError(
                f"{row['PDB']} {row['Condition']}: expected {to!r} at 0-based {index} of the "
                f"mutant {chain} chain, found {sequence[index]!r}"
            )
        (wt_h if chain == "H" else wt_l)[index] = frm
        outside += index >= (h_end if chain == "H" else l_end)
        mutations.append(Mutation(chain, index, frm, to))

    return {
        "pdb": row["PDB"],
        "condition": row["Condition"],
        "pkd": -np.log10(row["Affinity"]),
        "affinity_molar": row["Affinity"],
        "n_mut": len(mutations),
        "muts": ";".join(m.token() for m in mutations),
        "n_mut_outside_variable_domain": outside,
        "vh_mut": vh[:h_end],
        "vl_mut": vl[:l_end],
        "vh_wt": "".join(wt_h)[:h_end],
        "vl_wt": "".join(wt_l)[:l_end],
        "vh_cdr": vh_cdr,
        "vl_cdr": vl_cdr,
        "epitope_seq": row["Epitope_Seq"],
        "hchain": row["Hchain"],
        "lchain": row["Lchain"],
        "antigen_chain": row["antigen_chain"],
    }


def resolve(frame: pd.DataFrame, fr4_length: int = 11) -> tuple[pd.DataFrame, pd.DataFrame]:
    """-> (resolved, rejected). Rejected rows are returned, never dropped silently."""
    kept, rejected = [], []
    for _, row in frame.iterrows():
        try:
            kept.append(_resolve_row(row, fr4_length))
        except ValueError as error:
            rejected.append({"pdb": row["PDB"], "condition": row["Condition"],
                             "reason": str(error)})
    resolved = pd.DataFrame(kept)
    assert_one_wild_type_per_structure(resolved)
    return resolved, pd.DataFrame(rejected, columns=["pdb", "condition", "reason"])


def assert_one_wild_type_per_structure(resolved: pd.DataFrame) -> None:
    """Every row of a structure must revert to the same wild type.

    Independent of property 3, which used the ``to`` residues rather than ``from``.
    """
    if resolved.empty or "pdb" not in resolved.columns:
        return
    counts = resolved.groupby("pdb")[["vh_wt", "vl_wt"]].nunique()
    bad = counts[(counts > 1).any(axis=1)]
    if len(bad):
        raise ValueError(f"more than one reconstructed wild type for:\n{bad}")


def noise_floor(resolved: pd.DataFrame) -> dict:
    """Replicate spread of duplicate ``(pdb, condition)`` keys, before collapsing.

    Disagreeing keys are re-measurements and keys agreeing to the digit are
    copies, so the two are reported separately.
    """
    grouped = resolved.groupby(["pdb", "condition"])["pkd"]
    groups = [values.to_numpy() for _, values in grouped if len(values) > 1]
    conflicting = [v for v in groups if len(set(v.tolist())) > 1]

    def pooled(sets):
        numerator = sum(np.var(v, ddof=1) * (len(v) - 1) for v in sets)
        denominator = sum(len(v) - 1 for v in sets)
        return float(np.sqrt(numerator / denominator)) if denominator else float("nan")

    spreads = np.array([v.max() - v.min() for v in conflicting])
    return {
        "rows": len(resolved),
        "distinct_keys": grouped.ngroups,
        "duplicate_keys": len(groups),
        "agreeing_keys": len(groups) - len(conflicting),
        "conflicting_keys": len(conflicting),
        "replicate_sd_conflicting_only": pooled(conflicting),
        "replicate_sd_all_duplicates": pooled(groups),
        "spread_median": float(np.median(spreads)) if spreads.size else float("nan"),
        "spread_max": float(spreads.max()) if spreads.size else float("nan"),
    }


def censored_structures(resolved: pd.DataFrame, share: float) -> dict[str, float]:
    """Structures whose tightest affinity repeats beyond ``share`` of their rows.

    A pile-up at an instrument's limit is censoring, not measurement, and those
    rows all tie at the end of the scale the ranking cares about.
    """
    out = {}
    for pdb, group in resolved.groupby("pdb"):
        tightest = group["affinity_molar"].min()
        pinned = float((group["affinity_molar"] == tightest).mean())
        if pinned > share and len(group) > 2:
            out[str(pdb)] = pinned
    return out


def purge_censored(resolved: pd.DataFrame, share: float) -> tuple[pd.DataFrame, dict]:
    """Drop rows pinned at a structure's detection limit. -> (kept, flagged).

    One implementation for both arms: the antigen side was gated on depth alone
    while the antibody side purged, which is the same data defect treated two
    different ways.
    """
    flagged = censored_structures(resolved, share)
    kept = resolved
    for pdb in flagged:
        tightest = kept.loc[kept["pdb"] == pdb, "affinity_molar"].min()
        kept = kept[~((kept["pdb"] == pdb) & (kept["affinity_molar"] == tightest))]
    return kept.reset_index(drop=True), flagged


def collapse_duplicates(resolved: pd.DataFrame) -> pd.DataFrame:
    """One row per `(pdb, condition)`, averaging pKd. Run `noise_floor` first."""
    carried = {
        column: (column, "first")
        for column in resolved.columns
        if column not in {"pkd", "affinity_molar", "pdb", "condition"}
    }
    out = resolved.groupby(["pdb", "condition"], as_index=False).agg(
        pkd=("pkd", "mean"), affinity_molar=("affinity_molar", "mean"), **carried
    )
    return out.sort_values(["pdb", "condition"], ignore_index=True)
