#!/usr/bin/env python
"""Record or verify SHA256 of every raw file. Raw is read-only."""
from __future__ import annotations

import logging
import sys

from abbind import artifacts, paths


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    files = sorted(p for p in paths.RAW.rglob("*") if p.is_file()
                   and not p.name.startswith("."))
    if not files:
        logging.error("no raw files under %s; see the README", paths.RAW)
        return 1
    digests = {str(p.relative_to(paths.RAW)): artifacts.file_sha256(p) for p in files}
    target = paths.RAW_CHECKSUMS
    if not target.is_file():
        artifacts._atomic_replace(target, lambda p: p.write_text(
            "\n".join(f"{v}  {k}" for k, v in digests.items()) + "\n"))
        logging.info("wrote %d checksums to %s", len(digests), target)
        return 0
    recorded = dict(
        (line.split("  ", 1)[1], line.split("  ", 1)[0])
        for line in target.read_text().splitlines() if line.strip()
    )
    problems = [k for k in set(recorded) | set(digests)
                if recorded.get(k) != digests.get(k)]
    for key in sorted(problems):
        logging.error("MISMATCH %s: recorded=%s actual=%s", key,
                      recorded.get(key, "absent"), digests.get(key, "absent"))
    logging.info("%d files checked, %d problems", len(digests), len(problems))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
