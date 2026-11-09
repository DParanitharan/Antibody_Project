"""AbBiBench loader.

Schema is three columns: ``heavy_chain_seq``, ``binding_score``,
``light_chain_seq``. There is no mutation column, so mutations are derived from
the sequences against the shipped crystal structure, which carries the matured
allele at every variable position and so fixes the reference frame. Two library
shapes occur: biallelic combinatorial (both frames defined) and deep mutational
scan (up to 20 alleles, one parent only).
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd

from abbind import paths
from abbind.data.structures import chain_sequences

_COLUMNS = {"heavy_chain_seq", "binding_score", "light_chain_seq"}
FRAMES = ("germline", "matured")


COMBINATORIAL = "combinatorial_biallelic"
DMS = "deep_mutational_scan"


MIN_BIN = 20


@dataclass(frozen=True)
class System:
    """One system resolved against its structure.

    ``variable_h``/``variable_l`` are 0-based positions varying in the library.
    ``modal_agreement`` is the share of those where the commonest allele equals
    the crystal residue --- two independent routes to one parent.
    """

    name: str
    pdb: str
    heavy_chain: str
    light_chain: str
    antigen_chains: tuple[str, ...]
    variable_h: tuple[int, ...]
    variable_l: tuple[int, ...]
    library_type: str
    germline_h: str
    germline_l: str
    matured_h: str
    matured_l: str
    floor: float
    modal_agreement: float

    @property
    def distinct_frames(self) -> tuple[str, ...]:
        """Frames that differ for this system. A scan has only one parent."""
        return FRAMES if self.library_type == COMBINATORIAL else ("matured",)

    def reference(self, frame: str) -> tuple[str, str]:
        if frame not in FRAMES:
            raise ValueError(f"frame must be one of {FRAMES}, got {frame!r}")
        return (
            (self.germline_h, self.germline_l) if frame == "germline"
            else (self.matured_h, self.matured_l)
        )


def available_systems() -> list[str]:
    """Systems that have a benchmarking CSV. Metadata keys do not all match."""
    suffixes = ("_benchmarking_data.csv", "_benchmarking_data_trimmed.csv")
    names = []
    for path in paths.ABBIBENCH_AFFINITY.glob("*_benchmarking_data*.csv"):
        for suffix in suffixes:
            if path.name.endswith(suffix):
                names.append(path.name[: -len(suffix)])
                break
    return sorted(names)


def load_metadata(path=None) -> dict:
    """Per-system chain assignment. Assuming ``H``/``L`` is wrong for 7 of 17."""
    path = path or paths.ABBIBENCH_METADATA
    with open(path) as handle:
        return json.load(handle)


def _csv_path(system: str) -> paths.Path:
    for suffix in ("_benchmarking_data.csv", "_benchmarking_data_trimmed.csv"):
        candidate = paths.ABBIBENCH_AFFINITY / f"{system}{suffix}"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"no benchmarking CSV for system {system!r}")


def load_system_table(system: str) -> pd.DataFrame:
    """Read one system's CSV and assert its three-column schema."""
    table = pd.read_csv(_csv_path(system))
    if set(table.columns) != _COLUMNS:
        raise ValueError(f"{system}: expected columns {_COLUMNS}, got {set(table.columns)}")
    if table["heavy_chain_seq"].str.len().nunique() != 1:
        raise ValueError(f"{system}: heavy chains are not a fixed length; positional diff invalid")
    if table["light_chain_seq"].str.len().nunique() != 1:
        raise ValueError(f"{system}: light chains are not a fixed length; positional diff invalid")
    return table


def _metadata_key(system: str, metadata: dict) -> str:
    if system in metadata:
        return system
    stem = system.rsplit("_", 1)[0]
    if stem in metadata:
        return stem
    raise KeyError(f"no metadata entry for system {system!r}")


def _variable_positions(column: pd.Series) -> tuple[int, ...]:
    matrix = np.array([list(s) for s in column.to_numpy()])
    return tuple(i for i in range(matrix.shape[1]) if len(set(matrix[:, i].tolist())) > 1)


def resolve_system(system: str, metadata: dict | None = None) -> System:
    """Locate a system's variable positions and its two reference sequences."""
    metadata = metadata or load_metadata()
    meta = metadata[_metadata_key(system, metadata)]
    table = load_system_table(system)
    structure = chain_sequences(paths.ABBIBENCH_STRUCTURES / f"{meta['pdb']}.pdb")

    first_h = table["heavy_chain_seq"].iloc[0]
    first_l = table["light_chain_seq"].iloc[0]
    var_h = _variable_positions(table["heavy_chain_seq"])
    var_l = _variable_positions(table["light_chain_seq"])

    references, biallelic, modal_hits, modal_total = {}, True, 0, 0
    for chain_key, column, meta_key, first, variable in (
        ("h", "heavy_chain_seq", "heavy_chain", first_h, var_h),
        ("l", "light_chain_seq", "light_chain", first_l, var_l),
    ):
        crystal = structure.get(meta[meta_key], "")
        if variable and len(crystal) != len(first):
            raise ValueError(
                f"{system}: structure {meta['pdb']} chain {meta[meta_key]} has length "
                f"{len(crystal)} but the library's is {len(first)}, so the crystal cannot "
                "anchor the reference frame"
            )
        matured, germline = list(first), list(first)
        alleles = np.array([list(s) for s in table[column].to_numpy()])
        for position in variable:
            counts = Counter(alleles[:, position].tolist())
            options = sorted(counts)
            if crystal[position] not in counts:
                raise ValueError(
                    f"{system} {chain_key}{position}: crystal residue {crystal[position]!r} is "
                    f"not observed among the library alleles {options}, so the crystal is not "
                    "this library's parent"
                )
            modal_total += 1
            modal_hits += counts.most_common(1)[0][0] == crystal[position]
            matured[position] = crystal[position]
            if len(options) == 2:
                germline[position] = next(a for a in options if a != crystal[position])
            else:
                # A scan has no second end: every non-parent allele is one of
                # many, so "germline" is undefined and collapses to the parent.
                biallelic = False
                germline[position] = crystal[position]
        references[chain_key] = ("".join(germline), "".join(matured))

    return System(
        name=system,
        pdb=meta["pdb"],
        heavy_chain=meta["heavy_chain"],
        light_chain=meta["light_chain"],
        antigen_chains=tuple(meta["antigen_chains"]),
        variable_h=var_h,
        variable_l=var_l,
        library_type=COMBINATORIAL if biallelic else DMS,
        germline_h=references["h"][0], matured_h=references["h"][1],
        germline_l=references["l"][0], matured_l=references["l"][1],
        floor=float(table["binding_score"].min()),
        modal_agreement=(modal_hits / modal_total) if modal_total else float("nan"),
    )


def polarity_rho(system: str, metadata: dict | None = None) -> float:
    """Spearman of (distance from crystal, score), floor rows purged.

    The crystal is a known binder, so under normal polarity score falls with
    distance and this is negative. No language model. Validated on the four
    established systems (-0.374, -0.372, -0.520, -0.531); nan for a single-mutant
    library, where distance is constant.

    Precondition: variants must be random with respect to affinity. On a designed
    library distance tracks design effort rather than damage, so a positive value
    means the instrument declines to answer, never that labels are inverted.
    """
    from scipy.stats import spearmanr

    resolved = resolve_system(system, metadata)
    table = load_system_table(system)
    kept = table[table["binding_score"] > resolved.floor]
    if kept.empty:
        return float("nan")
    distance = _distance(kept, resolved, "matured")
    if len(set(distance.tolist())) < 2:
        return float("nan")
    return float(spearmanr(distance, kept["binding_score"]).statistic)


def polarity_audit(systems=None, metadata: dict | None = None) -> pd.DataFrame:
    """Every system's polarity reading, plus the instrument's precondition check.

    ``bin_mean_trend`` is the Spearman of (distance, mean score) over bins of at
    least ``MIN_BIN`` rows. Random variants trend negative; a designed library
    trends positive, marking the reading inapplicable rather than inverted.
    """
    from scipy.stats import spearmanr

    metadata = metadata or load_metadata()
    systems = sorted(systems or available_systems())
    rows = []
    for name in systems:
        resolved = resolve_system(name, metadata)
        table = load_system_table(name)
        kept = table[table["binding_score"] > resolved.floor]
        distance = _distance(kept, resolved, "matured") if len(kept) else np.array([])
        row = {"system": name, "library_type": resolved.library_type,
               "n_rows": len(table), "n_kept": len(kept),
               "rho": float("nan"), "d_max": 0, "n_bins": 0,
               "bin_mean_trend": float("nan"), "verdict": "undefined"}
        if len(set(distance.tolist())) >= 2:
            row["rho"] = float(spearmanr(distance, kept["binding_score"]).statistic)
            row["d_max"] = int(distance.max())
            profile = pd.DataFrame(
                {"d": distance, "y": kept["binding_score"].to_numpy()}
            ).groupby("d")["y"].agg(["size", "mean"])
            profile = profile[profile["size"] >= MIN_BIN]
            row["n_bins"] = len(profile)
            if len(profile) > 2:
                row["bin_mean_trend"] = float(
                    spearmanr(profile.index, profile["mean"]).statistic
                )
            row["verdict"] = _polarity_verdict(row["rho"], row["bin_mean_trend"])
        rows.append(row)
    return pd.DataFrame(rows)


def _polarity_verdict(rho: float, trend: float) -> str:
    """A positive reading means the instrument does not apply, never 'inverted'."""
    if not np.isfinite(rho):
        return "undefined"
    if rho > 0.05 or (np.isfinite(trend) and trend > 0.5):
        return "inapplicable_designed_library"
    if rho < -0.05:
        return "normal"
    return "flat"


def _distance(table: pd.DataFrame, system: System, frame: str) -> np.ndarray:
    reference_h, reference_l = system.reference(frame)
    total = np.zeros(len(table), dtype=int)
    for column, reference, variable in (
        ("heavy_chain_seq", reference_h, system.variable_h),
        ("light_chain_seq", reference_l, system.variable_l),
    ):
        if not variable:
            continue
        matrix = np.array([list(s) for s in table[column].to_numpy()])
        index = list(variable)
        total += (matrix[:, index] != np.array(list(reference))[index]).sum(axis=1)
    return total


def resolve(system: str, frame: str = "germline", metadata: dict | None = None,
            purge_floor: bool = True) -> tuple[pd.DataFrame, System]:
    """Build the working frame for one system, in one reference frame.

    Output columns match the A*STAR loader's, so the feature layer is shared.
    """
    resolved = resolve_system(system, metadata)
    table = load_system_table(system)
    if purge_floor:
        table = table[table["binding_score"] > resolved.floor].copy()
    reference_h, reference_l = resolved.reference(frame)

    tokens: list[str] = []
    counts: list[int] = []
    for heavy, light in zip(table["heavy_chain_seq"], table["light_chain_seq"], strict=True):
        row: list[str] = []
        for chain, sequence, reference, variable in (
            ("H", heavy, reference_h, resolved.variable_h),
            ("L", light, reference_l, resolved.variable_l),
        ):
            row.extend(
                f"{chain}:{p}:{reference[p]}>{sequence[p]}"
                for p in variable if sequence[p] != reference[p]
            )
        tokens.append(";".join(row))
        counts.append(len(row))

    out = pd.DataFrame({
        "system": system,
        "score": table["binding_score"].to_numpy(),
        "n_mut": counts,
        "muts": tokens,
        "vh_mut": table["heavy_chain_seq"].to_numpy(),
        "vl_mut": table["light_chain_seq"].to_numpy(),
        "vh_wt": reference_h,
        "vl_wt": reference_l,
        "frame": frame,
    })
    return out.reset_index(drop=True), resolved
