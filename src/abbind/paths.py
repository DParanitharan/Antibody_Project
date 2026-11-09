"""The one place directory locations are defined.

Every path derives from :data:`ROOT`, found by walking up to the directory
holding ``pyproject.toml``. Nothing hardcodes an absolute path, so a clone works
wherever it is placed.
"""
from __future__ import annotations

from pathlib import Path


def _find_root() -> Path:
    """Walk up from this file to the directory holding ``pyproject.toml``."""
    for candidate in Path(__file__).resolve().parents:
        if (candidate / "pyproject.toml").is_file():
            return candidate
    raise RuntimeError("repository root not found: no pyproject.toml above " + __file__)


ROOT = _find_root()

CONFIG = ROOT / "config"
DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
CACHE = ROOT / "cache"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
TABLES = REPORTS / "tables"

# Named individually so a missing file fails with a path rather than a KeyError
# three stages later.
ASTAR_XLSX = RAW / "NEW_Dataset.xlsx"
ABBIBENCH = RAW / "AbBiBench"
ABBIBENCH_AFFINITY = ABBIBENCH / "binding_affinity"
ABBIBENCH_STRUCTURES = ABBIBENCH / "complex_structure"
ABBIBENCH_METADATA = ABBIBENCH / "metadata.json"

# Checked-in configuration.
DEFAULT_CONFIG = CONFIG / "default.yaml"
CURATION_MANIFEST = CONFIG / "curation_manifest.csv"
RAW_CHECKSUMS = CONFIG / "raw_checksums.txt"

# Structures for A*STAR are fetched from RCSB rather than redistributed; they
# land here and are treated as a cache, not as raw input.
PDB_CACHE = CACHE / "pdb"
EMBEDDING_CACHE = CACHE / "embeddings"

_WRITABLE = (INTERIM, PROCESSED, CACHE, PDB_CACHE, EMBEDDING_CACHE, FIGURES, TABLES)


def ensure_writable_dirs() -> None:
    """Create the derived-output directories. Never touches :data:`RAW`."""
    for directory in _WRITABLE:
        directory.mkdir(parents=True, exist_ok=True)
