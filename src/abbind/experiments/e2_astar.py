"""E2: A*STAR, rungs R5a (unseen complex, n=7) and R5b (unseen antigen, n=6).

The science metric. Nothing is tuned here; complexity is re-selected inside each
training fold. At n=7 the paired test's smallest two-sided p is 0.0156, so
significance needs every group to move the same way. A null is a result.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from abbind import artifacts, mutations, paths, pipeline, plm
from abbind.config import load_config, load_manifest
from abbind.experiments import evaluate
from abbind.features import assemble, embeddings, structure
from abbind.splits import leave_one_group_out

log = logging.getLogger(__name__)

BASELINES = {
    "zero_shot_llr": "llr_sum",
    "blosum62": "blosum62_sum",
    "physicochem_hydropathy": "d_hydropathy_absmax",
    "physicochem_volume": "d_volume_absmax",
    "mutation_count": "n_mut:neg",
}


def build_blocks(work: pd.DataFrame, config: dict, runner=None,
                 reductions=("whole_absolute", "whole_delta", "local_delta")) -> dict:
    """Every feature block for A*STAR, including both representations.

    The likelihood block uses the wild-type marginal, so the whole probability
    arm costs nine forward passes rather than 298.
    """
    runner = runner or plm.AbLang2(batch_size=config.batch_size)
    contacts = pipeline.astar_contacts(work)
    blocks = pipeline.build_tabular_blocks(
        work, contacts, include_cdr=True,
        include_chain_indicators=config.include_chain_indicators,
    )

    log_probs = {}
    for pdb, group in work.groupby("pdb"):
        row = group.iloc[0]
        log_probs[str(pdb)] = runner.log_probs(row["vh_wt"], row["vl_wt"])
    likelihood = pd.DataFrame([
        mutations.aggregate_llr(
            mutations.llr_per_mutation(row["muts"], *log_probs[str(row["pdb"])])
        )
        for _, row in work.iterrows()
    ], index=work.index)
    blocks[assemble.LIKELIHOOD_BLOCK] = likelihood

    for reduction in reductions:
        blocks[f"{assemble.EMBEDDING_BLOCK}:{reduction}"] = embeddings.build(
            work, runner, reduction,
            neighbourhood=config.neighbourhood,
            batch_size=config.batch_size,
        )
    return blocks


def run(config=None, manifest=None, reductions=("whole_absolute", "whole_delta", "local_delta"),
        families=None, quick: bool = False) -> dict:
    """Run R5a and R5b for every arm and family, plus baselines and controls."""
    config = config or load_config()
    manifest = manifest or load_manifest()
    paths.ensure_writable_dirs()
    seed = config.seed
    families = families or list(config.families)

    work = pipeline.load_prepared_astar()
    manifest.assert_admitted("astar", work["pdb"].unique())
    blocks = build_blocks(work, config, reductions=reductions)

    y = work["pkd"].to_numpy(dtype=float)
    arm_spec = assemble.arms(reductions, include_cdr=True)
    settings = config.run("e2")
    inner = 3 if quick else settings["inner_folds"]
    candidates = 4 if quick else settings["n_candidates"]

    stamp = artifacts.run_stamp(config.settings_hash, inner_folds=inner,
                                n_candidates=candidates)
    # Keyed by the settings, so a changed setting starts a new directory rather
    # than resuming the previous run's answers under a new name.
    checkpoints = paths.INTERIM / "e2_checkpoints" / artifacts.settings_hash(
        config.settings_hash, inner, candidates, tuple(families), tuple(reductions))
    checkpoints.mkdir(parents=True, exist_ok=True)

    per_fold = {}
    for rung, group_column, expected in (("R5a", "system_group", 7), ("R5b", "antigen_group", 6)):
        groups = work[group_column].to_numpy()
        if len(np.unique(groups)) != expected:
            raise ValueError(
                f"{rung} expects {expected} groups, found {len(np.unique(groups))}"
            )
        folds = list(leave_one_group_out(groups))
        for arm, wanted in arm_spec.items():
            # One checkpoint per (rung, arm): a run that dies loses at most the
            # arm in flight, and re-running resumes rather than starting over.
            target = checkpoints / f"{rung}_{arm.replace(':', '-')}.csv"
            if target.is_file():
                per_fold[(rung, arm)] = pd.read_csv(target)
                log.info("resuming %s %s from checkpoint", rung, arm)
                continue
            X = assemble.combine(blocks, wanted)
            table = evaluate.evaluate_folds(
                X, y, groups, folds, families, seed,
                inner_folds=inner, n_candidates=candidates,
                k_values=config.topk, min_group_for_topk=config.min_depth_topk,
            )
            table.insert(0, "rung", rung)
            table.insert(1, "arm", arm)
            artifacts.write_table(table, target, stamp)
            per_fold[(rung, arm)] = table
            log.info("%s %s done (%d rows)", rung, arm, len(table))

    combined = pd.concat(per_fold.values(), ignore_index=True)
    artifacts.write_table(combined, paths.TABLES / "e2_astar_per_fold.csv", stamp)
    summary = evaluate.summarise(
        combined, by=("rung", "arm", "family"),
        resamples=config.bootstrap_resamples, seed=seed,
    )
    artifacts.write_table(summary, paths.TABLES / "e2_astar_summary.csv", stamp)

    # Baselines need the columns from every block, so assemble them all once.
    everything = assemble.combine(blocks, list(blocks))
    baseline_rows = []
    for rung, group_column in (("R5a", "system_group"), ("R5b", "antigen_group")):
        table = evaluate.evaluate_baselines(
            everything, y, work[group_column].to_numpy(), BASELINES,
            k_values=config.topk, min_group_for_topk=config.min_depth_topk,
        )
        table.insert(0, "rung", rung)
        baseline_rows.append(table)
    baselines = pd.concat(baseline_rows, ignore_index=True)
    artifacts.write_table(baselines, paths.TABLES / "e2_astar_baselines.csv", stamp)
    baseline_summary = evaluate.summarise(
        baselines, by=("rung", "baseline"),
        resamples=config.bootstrap_resamples, seed=seed,
    )
    artifacts.write_table(baseline_summary, paths.TABLES / "e2_astar_baseline_summary.csv", stamp)

    control = evaluate.label_shuffle_control(
        assemble.combine(blocks, arm_spec["tabular+llr"]), y,
        work["system_group"].to_numpy(),
        list(leave_one_group_out(work["system_group"].to_numpy())),
        "random_forest", seed, n_repeats=2 if quick else 3,
    )
    artifacts.write_table(control, paths.TABLES / "e2_astar_label_shuffle.csv", stamp)

    cdr_variation = (
        pd.DataFrame({"pdb": work["pdb"], "cdr_set": structure.cdr_set(work)})
        .groupby("pdb")["cdr_set"].nunique().rename("distinct_cdr_sets").reset_index()
    )
    artifacts.write_table(cdr_variation, paths.TABLES / "e2_astar_cdr_variation.csv", stamp)

    return {
        "per_fold": combined, "summary": summary,
        "baselines": baseline_summary, "label_shuffle": control,
        "cdr_variation": cdr_variation,
        "n_rows": len(work), "n_features_by_arm": {
            arm: assemble.combine(blocks, wanted).shape[1]
            for arm, wanted in arm_spec.items()
        },
    }
