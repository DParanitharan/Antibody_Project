"""Atomic writes, settings hashing, and the provenance stamp carried by results."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)


def settings_hash(*parts) -> str:
    """Short stable hash of anything JSON-serialisable."""
    blob = json.dumps(parts, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def file_sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_replace(target: Path, write) -> Path:
    """Write via a temporary file in the same directory, then rename."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=target.parent, suffix=target.suffix)
    os.close(handle)
    try:
        write(Path(temporary))
        os.replace(temporary, target)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    return target


def write_table(frame: pd.DataFrame, target, stamp: dict | None = None) -> Path:
    """Write a result table atomically, with the provenance stamp as columns.

    The stamp is per row so that a table can be concatenated with another run's
    without losing which run each number came from.
    """
    out = frame.copy()
    for key, value in (stamp or {}).items():
        out[key] = value
    return _atomic_replace(Path(target), lambda p: out.to_csv(p, index=False))


def write_parquet(frame: pd.DataFrame, target) -> Path:
    return _atomic_replace(Path(target), lambda p: frame.to_parquet(p, index=False))


def write_json(payload: dict, target) -> Path:
    return _atomic_replace(
        Path(target), lambda p: p.write_text(json.dumps(payload, indent=2, default=str))
    )
