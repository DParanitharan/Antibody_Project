"""Stage orchestration: raw files in, model-ready frames out.

Each function owns one stage, writes one artefact, and records what it dropped
and why. Nothing is cleaned silently: a row dropped without a reason is a row
missing from a later count with no way to find out why.
"""
from __future__ import annotations

import json
import platform
import sys
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from abbind import artifacts, paths
from abbind.config import load_config, load_manifest
from abbind.data import abbibench, astar, grouping, structures
from abbind.features import composition, structure, substitution


def _json_columns(frame: pd.DataFrame, columns) -> pd.DataFrame:
    out = frame.copy()
    for column in columns:
        if column in out.columns:
            out[column] = out[column].map(json.dumps)
    return out


def _parse_json_columns(frame: pd.DataFrame, columns) -> pd.DataFrame:
    out = frame.copy()
    for column in columns:
        if column in out.columns:
            out[column] = out[column].map(lambda s: [tuple(x) for x in json.loads(s)])
    return out


def prepare_astar(config=None, manifest=None) -> dict:
    """A*STAR: filter to antibody-side, convert to pKd, purge censoring, collapse.

    Order matters: the noise floor is measured before duplicates are collapsed,
    since collapsing destroys it, and censoring is purged before depth is
    counted, since purging is what pushes a structure below the threshold.
    """
    config = config or load_config()
    manifest = manifest or load_manifest()
    paths.ensure_writable_dirs()
    report = {}

    raw = astar.load_raw()
    report["raw_rows"] = len(raw)
    side = astar.antibody_side(raw, config.astar_quarantine)
    report["antibody_side_rows"] = len(side)
    report["antibody_side_structures"] = int(side["PDB"].nunique())

    resolved, rejected = astar.resolve(side, config.fr4_length)
    report["resolved_rows"] = len(resolved)
    report["rejected_rows"] = len(rejected)
    report["rejected_structures"] = sorted(rejected["pdb"].unique().tolist())

    report["noise_floor"] = astar.noise_floor(resolved)

    censored = astar.censored_structures(resolved, config.censoring_share)
    report["censored_structures"] = censored
    before = len(resolved)
    for pdb, _ in censored.items():
        tightest = resolved.loc[resolved["pdb"] == pdb, "affinity_molar"].min()
        resolved = resolved[
            ~((resolved["pdb"] == pdb) & (resolved["affinity_molar"] == tightest))
        ]
    report["censored_rows_purged"] = before - len(resolved)

    collapsed = astar.collapse_duplicates(resolved)
    report["collapsed_rows"] = len(collapsed)

    admitted = set(manifest.admitted("astar"))
    unexpected = sorted(
        pdb for pdb in admitted
        if (collapsed["pdb"] == pdb).sum() < config.min_depth
    )
    if unexpected:
        raise ValueError(
            f"structures admitted by the gate but below depth {config.min_depth} "
            f"after cleaning: {unexpected}. Either the gate or the cleaning is wrong."
        )
    work = collapsed[collapsed["pdb"].isin(admitted)].reset_index(drop=True)
    report["settings_hash"] = config.settings_hash
    report["admitted_rows"] = len(work)
    report["admitted_structures"] = sorted(work["pdb"].unique().tolist())

    groups = grouping.astar_groups(
        work, config.kmer, config.group_threshold
    )
    report["duplicate_measurement_tables"] = grouping.duplicate_measurement_tables(work)
    work = work.merge(groups, on="pdb", how="left")
    report["r5a_units"] = int(work["system_group"].nunique())
    report["r5b_units"] = int(work["antigen_group"].nunique())

    stamp = {"settings_hash": config.settings_hash}
    artifacts.write_parquet(_json_columns(work, ("vh_cdr", "vl_cdr")),
                            paths.INTERIM / "astar.parquet")
    artifacts.write_table(rejected, paths.TABLES / "astar_rejected_rows.csv", stamp)
    artifacts.write_table(pd.DataFrame([report["noise_floor"]]),
                          paths.TABLES / "astar_noise_floor.csv", stamp)
    return report


def load_prepared_astar() -> pd.DataFrame:
    frame = pd.read_parquet(paths.INTERIM / "astar.parquet")
    return _parse_json_columns(frame, ("vh_cdr", "vl_cdr"))


def prepare_abbibench(config=None, manifest=None, frame_name: str = "germline") -> dict:
    """AbBiBench: admitted systems only, floor purged, mutations derived."""
    config = config or load_config()
    manifest = manifest or load_manifest()
    paths.ensure_writable_dirs()
    manifest.assert_label_family("abbibench", config.raw["abbibench"]["label_family"])
    metadata = abbibench.load_metadata()

    parts, report = [], {"systems": {}}
    for system in manifest.admitted("abbibench"):
        resolved_system = abbibench.resolve_system(system, metadata)
        chosen = frame_name if frame_name in resolved_system.distinct_frames else "matured"
        table, info = abbibench.resolve(
            system, chosen, metadata, config.purge_floor
        )
        parts.append(table)
        report["systems"][system] = {
            "rows": len(table),
            "library_type": info.library_type,
            "frame_used": chosen,
            "variable_h": len(info.variable_h),
            "variable_l": len(info.variable_l),
            "modal_agreement": info.modal_agreement,
            "floor": info.floor,
            "polarity_rho": float(manifest.row("abbibench", system)["polarity_rho"]),
        }
    combined = pd.concat(parts, ignore_index=True)
    report["total_rows"] = len(combined)
    artifacts.write_parquet(combined, paths.INTERIM / "abbibench.parquet")
    artifacts.write_table(
        pd.DataFrame(report["systems"]).T.reset_index(names="system"),
        paths.TABLES / "abbibench_systems.csv",
        {"settings_hash": config.settings_hash},
    )
    return report


def astar_contacts(work: pd.DataFrame) -> dict[str, dict[str, set[int]]]:
    """Paratope contacts per admitted structure, fetched from RCSB once.

    Chain tags come from each row's own columns, never assumed: ``1cz8`` is
    ``Y``/``X``/``V`` and ``1yy9`` is ``D``/``C``/``A``.
    """
    out = {}
    for pdb, group in work.groupby("pdb"):
        row = group.iloc[0]
        path = structures.fetch_pdb(str(pdb))
        antigen = [c for c in str(row["antigen_chain"]).split(",") if c]
        chains = {}
        for label, tag in (("H", row["hchain"]), ("L", row["lchain"])):
            if not isinstance(tag, str) or not tag:
                continue
            try:
                chains[label] = structures.paratope_contacts(path, tag, antigen)
            except KeyError:
                chains[label] = set()
        out[str(pdb)] = chains
    return out


def abbibench_contacts(manifest=None) -> dict[str, dict[str, set[int]]]:
    """Paratope contacts per admitted AbBiBench system, from the shipped PDBs."""
    manifest = manifest or load_manifest()
    metadata = abbibench.load_metadata()
    out = {}
    for system in manifest.admitted("abbibench"):
        resolved = abbibench.resolve_system(system, metadata)
        path = paths.ABBIBENCH_STRUCTURES / f"{resolved.pdb}.pdb"
        chains = {}
        for label, tag in (("H", resolved.heavy_chain), ("L", resolved.light_chain)):
            try:
                chains[label] = structures.paratope_contacts(
                    path, tag, list(resolved.antigen_chains)
                )
            except KeyError:
                chains[label] = set()
        out[system] = chains
    return out


def build_tabular_blocks(work: pd.DataFrame, contacts, include_cdr: bool,
                         include_chain_indicators: bool) -> dict[str, pd.DataFrame]:
    """Blocks 1, 2 and 4. Block 3 is built separately because it needs the model."""
    key = "pdb" if "pdb" in work.columns else "system"
    blocks = {
        "substitution": substitution.build(work["muts"]),
        "composition": composition.build(work["muts"], include_chain_indicators),
    }
    per_row = []
    for name, group in work.groupby(key, sort=False):
        per_row.append(
            structure.contact_features(group["muts"], contacts.get(str(name), {}))
            .set_index(group.index)
        )
    blocks["contacts"] = pd.concat(per_row).loc[work.index]
    if include_cdr:
        blocks["cdr"] = structure.cdr_counts(work)
    for frame in blocks.values():
        frame.index = work.index
    return blocks


def _head_commit() -> tuple[str, str]:
    """Read the current commit and branch by parsing ``.git`` as files.

    Deliberately not a ``git`` subprocess: this also works in an exported tree
    with no git binary present.
    """
    git_dir = paths.ROOT / ".git"
    head = git_dir / "HEAD"
    if not head.is_file():
        return "unavailable", "unavailable"
    text = head.read_text().strip()
    if not text.startswith("ref:"):
        return text, "detached"
    ref = text.split(" ", 1)[1].strip()
    branch = ref.rsplit("/", 1)[-1]
    ref_file = git_dir / ref
    if ref_file.is_file():
        return ref_file.read_text().strip(), branch
    packed = git_dir / "packed-refs"
    if packed.is_file():
        for line in packed.read_text().splitlines():
            if line.endswith(f" {ref}"):
                return line.split(" ", 1)[0], branch
    return "unavailable", branch


def provenance(config=None) -> dict:
    """A stamp tying every number to the code, data and settings that made it.

    Without it a results table cannot be re-derived or matched to a commit.
    """
    import hashlib

    config = config or load_config()
    commit, branch = _head_commit()
    digests = {}
    for path in sorted(paths.RAW.rglob("*")):
        if path.is_file() and not path.name.startswith("."):
            digests[str(path.relative_to(paths.RAW))] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()[:16]
    return {
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": commit,
        "branch": branch,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "seed": config.seed,
        "raw_sha256_prefixes": digests,
    }


def leakage_probe_table(blocks: dict, systems) -> pd.DataFrame:
    """Between-system over within-system spread for every built feature.

    A high ratio means the feature mostly encodes which system a row came from.
    """
    numeric = pd.concat(blocks.values(), axis=1).select_dtypes("number")
    return composition.leakage_probe(numeric, pd.Series(list(systems)))


def subsample_index(frame, column, cap, seed):
    """Row labels surviving a per-group cap, in the frame's own order.

    Labels rather than a frame, so blocks built on the full frame can be sliced
    to match: the embedding cache is keyed by row count, and subsampling first
    would miss it.
    """
    if not cap:
        return frame.index
    rng = np.random.default_rng(seed)
    keep = []
    for _, index in frame.groupby(column).groups.items():
        values = np.asarray(index)
        if len(values) > cap:
            values = rng.choice(values, size=cap, replace=False)
        keep.extend(values.tolist())
    return frame.index[frame.index.isin(set(keep))]


def subsample_per_group(frame, column, cap, seed):
    """Cap rows per group. Avoids groupby.apply, which drops the grouping column."""
    if not cap:
        return frame
    return frame.loc[subsample_index(frame, column, cap, seed)].reset_index(drop=True)
