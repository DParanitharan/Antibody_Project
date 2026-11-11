#!/usr/bin/env python
"""Run both preparation stages. Idempotent: outputs are overwritten."""
from __future__ import annotations

import logging

from abbind import artifacts, paths, pipeline
from abbind.config import load_config
from abbind.data.abbibench import polarity_audit


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    astar = pipeline.prepare_astar()
    abbibench = pipeline.prepare_abbibench()
    report = {"astar": astar, "abbibench": abbibench,
              "provenance": pipeline.provenance()}
    artifacts.write_json(report, paths.TABLES / "preparation_report.json")
    artifacts.write_table(polarity_audit(),
                          paths.TABLES / "polarity_audit.csv",
                          artifacts.run_stamp(load_config().settings_hash))
    logging.info("A*STAR  %d rows, R5a n=%d, R5b n=%d",
                 astar["admitted_rows"], astar["r5a_units"], astar["r5b_units"])
    logging.info("AbBiBench  %d rows across %d systems",
                 abbibench["total_rows"], len(abbibench["systems"]))
    logging.info("noise floor %.4f pKd (conflicting keys only)",
                 astar["noise_floor"]["replicate_sd_conflicting_only"])


if __name__ == "__main__":
    main()
