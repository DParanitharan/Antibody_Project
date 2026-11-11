"""PDB parsing and paratope contacts.

A*STAR's ``*_True_Epitopes_Pos`` columns hold antigen ranges, not antibody
positions, so antibody-side contacts must come from structures. Chain tags are
always passed in, never assumed: ``1cz8`` is ``Y``/``X``/``V``.
"""
from __future__ import annotations

import re
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np

from abbind import paths

_THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V",
}
RCSB_URL = "https://files.rcsb.org/download/{pdb_id}.pdb"
_PDB_ID = re.compile(r"^[0-9A-Za-z]{4}$")
CONTACT_CUTOFF = 4.5


def _residue_key(line: str) -> tuple[int, str]:
    """Sequence number plus insertion code. Both are needed: antibody structures
    routinely number CDR insertions 100A, 100B, so the number alone collides."""
    return int(line[22:26]), line[26]


def read_pdb(path) -> tuple[dict[str, dict], dict[str, list]]:
    """-> ``(residues, atoms)`` keyed by chain, as one-letter codes and
    ``(key, x, y, z)``.

    Heavy atoms only: most crystal structures carry no hydrogens, so counting
    them where they exist would make contacts depend on the deposition.
    """
    residues: dict[str, dict] = defaultdict(dict)
    atoms: dict[str, list] = defaultdict(list)
    with open(path) as handle:
        for line in handle:
            if not line.startswith("ATOM"):
                continue
            name = line[17:20].strip()
            if name not in _THREE_TO_ONE:
                continue
            chain = line[21]
            key = _residue_key(line)
            residues[chain][key] = _THREE_TO_ONE[name]
            if line[76:78].strip() != "H":
                atoms[chain].append(
                    (key, float(line[30:38]), float(line[38:46]), float(line[46:54]))
                )
    return dict(residues), dict(atoms)


def chain_sequences(path) -> dict[str, str]:
    """One-letter sequence per chain, in residue-number order."""
    residues, _ = read_pdb(path)
    return {chain: "".join(v[k] for k in sorted(v)) for chain, v in residues.items()}


def paratope_contacts(path, antibody_chain: str, antigen_chains,
                      cutoff: float = CONTACT_CUTOFF) -> set[int]:
    """0-based sequence indices of ``antibody_chain`` within ``cutoff`` of antigen.

    Positions in the chain's own ordered sequence, the frame the feature layer
    works in, rather than author residue numbers.
    """
    residues, atoms = read_pdb(path)
    if antibody_chain not in atoms:
        raise KeyError(f"{Path(path).name}: no chain {antibody_chain!r}; has {sorted(atoms)}")
    missing = [c for c in antigen_chains if c not in atoms]
    if missing:
        raise KeyError(f"{Path(path).name}: no antigen chain(s) {missing}; has {sorted(atoms)}")

    antigen = np.array([[x, y, z] for c in antigen_chains for _, x, y, z in atoms[c]])
    by_residue: dict[tuple, list] = defaultdict(list)
    for key, x, y, z in atoms[antibody_chain]:
        by_residue[key].append((x, y, z))

    order = sorted(residues[antibody_chain])
    index_of = {key: i for i, key in enumerate(order)}
    hits = set()
    for key, coordinates in by_residue.items():
        if key not in index_of:
            continue
        distances = np.sqrt(
            ((np.asarray(coordinates)[:, None, :] - antigen[None, :, :]) ** 2).sum(-1)
        )
        if (distances < cutoff).any():
            hits.add(index_of[key])
    return hits


def fetch_pdb(pdb_id: str, cache=None) -> Path:
    """Download a structure from RCSB once and reuse it.

    Written to the cache, not ``data/raw``: raw is read-only input obtained per
    the README, and these are derived by a network call.
    """
    if not _PDB_ID.match(pdb_id):
        raise ValueError(f"not a PDB accession: {pdb_id!r}")
    cache = Path(cache or paths.PDB_CACHE)
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / f"{pdb_id.lower()}.pdb"
    if target.is_file() and target.stat().st_size > 0:
        return target
    url = RCSB_URL.format(pdb_id=pdb_id.upper())
    with urllib.request.urlopen(url, timeout=60) as response:
        payload = response.read()
    if not payload.startswith(b"HEADER"):
        raise ValueError(f"{url} did not return a PDB file")
    target.write_bytes(payload)
    return target
