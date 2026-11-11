"""Atomic writes, settings hashing, and the provenance stamp carried by results."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import sys
import tempfile
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

import pandas as pd

from abbind import paths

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


def atomic_write(target, write) -> Path:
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


def head_commit() -> tuple[str, str]:
    """-> ``(commit, branch)``, read by parsing ``.git`` as files.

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


def raw_file_digests() -> dict[str, str]:
    """SHA256 prefix per raw input file."""
    if not paths.RAW.is_dir():
        return {}
    return {
        str(path.relative_to(paths.RAW)): file_sha256(path)[:16]
        for path in sorted(paths.RAW.rglob("*"))
        if path.is_file() and not path.name.startswith(".")
    }


@lru_cache(maxsize=1)
def raw_data_hash() -> str:
    """One hash over every raw input, so a table names its data snapshot."""
    return settings_hash(sorted(raw_file_digests().items()))


def run_stamp(settings: str, **extra) -> dict:
    """The columns every result table carries: code, data, settings.

    A number that does not name the commit and the data that produced it cannot
    be re-derived, which is the only reason to write it to a file at all.
    """
    commit, branch = head_commit()
    return {
        "settings_hash": settings,
        "commit": commit,
        "branch": branch,
        "raw_data_hash": raw_data_hash(),
        **extra,
    }


def provenance(seed: int | None = None) -> dict:
    """The full provenance record, written once per preparation run."""
    commit, branch = head_commit()
    return {
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": commit,
        "branch": branch,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "seed": seed,
        "raw_data_hash": raw_data_hash(),
        "raw_sha256_prefixes": raw_file_digests(),
    }


def write_table(frame: pd.DataFrame, target, stamp: dict | None = None) -> Path:
    """Write a result table atomically, with the provenance stamp as columns.

    The stamp is per row so that a table can be concatenated with another run's
    without losing which run each number came from.
    """
    out = frame.copy()
    for key, value in (stamp or {}).items():
        out[key] = value
    return atomic_write(Path(target), lambda p: out.to_csv(p, index=False))


def write_parquet(frame: pd.DataFrame, target) -> Path:
    return atomic_write(Path(target), lambda p: frame.to_parquet(p, index=False))


def write_json(payload: dict, target) -> Path:
    return atomic_write(
        Path(target), lambda p: p.write_text(json.dumps(payload, indent=2, default=str))
    )
