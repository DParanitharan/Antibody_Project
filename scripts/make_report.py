#!/usr/bin/env python
"""Apply the pre-registered reporting rules to every experiment that has run.

Thin entry point. E3 and E5 are absent on purpose: the transfer summary carries
no per-arm confidence interval, and the LambdaMART reference is read on top-k as
context, so neither belongs in the declared Benjamini-Hochberg family.
"""
from __future__ import annotations

import logging

import pandas as pd

from abbind import artifacts, paths, report
from abbind.config import load_config
from abbind.experiments import evaluate

EXPERIMENTS = (
    # An empty name keeps E2's existing filenames, which the dossier cites.
    {"name": "", "label": "e2", "rungs": ("R5a", "R5b"),
     "summary": "e2_astar_summary", "baselines": "e2_astar_baseline_summary",
     "per_fold": "e2_astar_per_fold", "prior": report.MEASURED_PRIOR},
    {"name": "e1", "label": "e1", "rungs": ("R1", "R2", "R3"),
     "summary": "e1_abbibench_summary", "baselines": "e1_abbibench_baseline_summary",
     "per_fold": "e1_abbibench_per_fold", "prior": None},
    # E6 scores baselines per group and writes no summary of them, so they are
    # summarised here rather than by re-running a finished experiment.
    {"name": "e6", "label": "e6", "rungs": ("antigen",),
     "summary": "e6_antigen_summary", "baselines": "e6_antigen_baselines",
     "per_fold": "e6_antigen_per_fold", "prior": None,
     "summarise_baselines": True},
)


def _load(stem: str) -> pd.DataFrame | None:
    path = paths.TABLES / f"{stem}.csv"
    return pd.read_csv(path) if path.is_file() else None


def _write_pooled(pooled: pd.DataFrame, config, filename: str, label: str) -> None:
    if pooled.empty:
        return
    artifacts.write_table(pooled, paths.TABLES / filename,
                          artifacts.run_stamp(config.settings_hash))
    logging.info("%s over %d tests at q=%.2f: %d survive", label, len(pooled),
                 config.bh_q, int(pooled["significant_in_family"].sum()))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    config = load_config()
    paths.ensure_writable_dirs()

    paired: dict[str, object] = {}
    collected: list[tuple[str, tuple[str, ...], pd.DataFrame]] = []
    for spec in EXPERIMENTS:
        loaded = {key: _load(spec[key]) for key in ("summary", "baselines", "per_fold")}
        missing = [spec[key] for key, table in loaded.items() if table is None]
        if missing:
            logging.info("skipping %s: %s not written yet", spec["label"],
                         ", ".join(missing))
            continue

        baselines = loaded["baselines"]
        if spec.get("summarise_baselines"):
            baselines = evaluate.summarise(
                baselines, by=("baseline",),
                resamples=config.bootstrap_resamples, seed=config.seed,
            )
        written = report.write_all(
            config, loaded["summary"], baselines, loaded["per_fold"],
            rungs=spec["rungs"], name=spec["name"], prior=spec["prior"],
        )
        logging.info("%s: %s", spec["label"], ", ".join(sorted(written)))
        paired.update({f"{spec['label']}:{key.removesuffix('_paired_bh')}": table
                       for key, table in written.items()
                       if key.endswith("_paired_bh")})
        collected.append((spec["label"], spec["rungs"], loaded["per_fold"]))

    _write_pooled(report.bh_across_family(paired, config.bh_q), config,
                  "report_bh_family.csv", "pooled BH")

    # A-31: the same declared family on A-21's unit, reported alongside the
    # primary test, never in place of it.
    sensitivity = {
        f"{label}:{rung}": report.paired_family(per_fold, rung, "tabular",
                                                config.bh_q, unit="group")
        for label, rungs, per_fold in collected for rung in rungs
    }
    _write_pooled(report.bh_across_family(sensitivity, config.bh_q), config,
                  "report_bh_family_group_unit.csv", "group-unit sensitivity BH")


if __name__ == "__main__":
    main()
