#!/usr/bin/env python
"""Run one experiment. Thin: parses arguments and calls into the library."""
from __future__ import annotations

import argparse
import logging

from abbind.experiments import (
    e1_abbibench,
    e2_astar,
    e3_transfer,
    e4_normality,
    e5_reference,
    e6_antigen,
)

RUNNERS = {
    "e1": e1_abbibench.run,
    "e2": e2_astar.run,
    "e3": e3_transfer.run,
    "e4": e4_normality.run,
    "e5": e5_reference.run,
    "e6": e6_antigen.run,
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True, choices=sorted(RUNNERS))
    parser.add_argument("--quick", action="store_true",
                        help="smaller inner search, for a wiring check only")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    kwargs = {"quick": True} if (args.quick and args.experiment == "e2") else {}
    result = RUNNERS[args.experiment](**kwargs)
    for key, value in result.items():
        if hasattr(value, "to_string"):
            logging.info("\n=== %s ===\n%s", key, value.to_string(index=False))
        else:
            logging.info("%s: %s", key, value)


if __name__ == "__main__":
    main()
