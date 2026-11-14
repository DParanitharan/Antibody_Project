#!/usr/bin/env python
"""Regenerate every exploratory figure and its table. Thin entry point."""
from __future__ import annotations

import logging

import pandas as pd

from abbind import artifacts, eda, paths, pipeline, report
from abbind.config import load_config, load_manifest
from abbind.data import astar, grouping
from abbind.experiments import evaluate

# Each experiment's results figure, one per rung. A single-rung experiment has no
# rung column and one set of baselines serves every rung of a k-fold experiment,
# so both are labelled here before the library filters on them.
RESULTS = (
    {"summary": "e2_astar_summary", "baselines": "e2_astar_baseline_summary",
     "rungs": ("R5a", "R5b"), "prior": report.MEASURED_PRIOR},
    {"summary": "e1_abbibench_summary", "baselines": "e1_abbibench_baseline_summary",
     "rungs": ("R1", "R2", "R3"), "prior": None},
    {"summary": "e6_antigen_summary", "baselines": "e6_antigen_baselines",
     "rungs": ("antigen",), "prior": None, "summarise_baselines": True},
)


def _labelled(frame: pd.DataFrame, rung: str) -> pd.DataFrame:
    return frame if "rung" in frame.columns else frame.assign(rung=rung)


def results_figures(config) -> list:
    """Dot-and-whisker per rung, for every experiment whose tables exist."""
    written = []
    for spec in RESULTS:
        summary_path = paths.TABLES / f"{spec['summary']}.csv"
        baseline_path = paths.TABLES / f"{spec['baselines']}.csv"
        if not summary_path.is_file():
            logging.info("skipping %s: not written yet", spec["summary"])
            continue
        summary = pd.read_csv(summary_path)
        baselines = pd.read_csv(baseline_path) if baseline_path.is_file() else None
        if baselines is not None and spec.get("summarise_baselines"):
            baselines = evaluate.summarise(
                baselines, by=("baseline",),
                resamples=config.bootstrap_resamples, seed=config.seed,
            )
        for rung in spec["rungs"]:
            frame = _labelled(summary, rung)
            if frame[frame["rung"] == rung].empty:
                continue
            written += eda.arm_comparison(
                frame, None if baselines is None else _labelled(baselines, rung),
                rung, prior=spec["prior"],
                name=f"results_arms_{rung.lower()}",
            )
    return written


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    config = load_config()
    manifest = load_manifest()
    paths.ensure_writable_dirs()
    stamp = artifacts.run_stamp(config.settings_hash)

    work = pipeline.load_prepared_astar()
    raw = astar.load_raw()
    side = astar.antibody_side(raw, config.astar_quarantine)
    resolved, _ = astar.resolve(side, config.fr4_length)
    censored = astar.censored_structures(resolved, config.censoring_share)

    written = []
    figure, table = eda.depth_and_ties(work)
    artifacts.write_table(table, paths.TABLES / "eda_depth_and_ties.csv", stamp)
    written.append(figure)
    written += eda.affinity_by_structure(work, censored)
    written += eda.noise_floor_figure(resolved)
    written += eda.censoring_figure(resolved)
    written += eda.polarity_figure(manifest.table)
    written += eda.mutation_counts(work)

    per_structure = work.groupby("pdb").first()
    for field, name, title in (
        ("epitope_seq", "eda_similarity_antigen", "Antigen 5-mer Jaccard"),
        ("vh_wt", "eda_similarity_heavy", "Heavy-chain 5-mer Jaccard"),
    ):
        sequences = {str(i): row[field] for i, row in per_structure.iterrows()}
        matrix = grouping.similarity_matrix(sequences, config.kmer)
        artifacts.write_table(matrix.reset_index(names="pdb"),
                              paths.TABLES / f"{name}.csv", stamp)
        written += eda.similarity_heatmap(matrix, name, title)

    probe_path = paths.TABLES / "e1_leakage_probe.csv"
    if probe_path.is_file():
        probe = pd.read_csv(probe_path).set_index("feature")
        written += eda.leakage_figure(probe)

    written += results_figures(config)

    transfer_path = paths.TABLES / "e3_transfer_summary.csv"
    if transfer_path.is_file():
        written += eda.transfer_curve(pd.read_csv(transfer_path))

    for path in written:
        logging.info("wrote %s", path.relative_to(paths.ROOT))


if __name__ == "__main__":
    main()
