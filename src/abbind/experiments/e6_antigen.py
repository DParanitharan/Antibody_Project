"""E6: the antigen-side arm, reported separately from everything else.

These A*STAR rows mutate the antigen, not the antibody, so the target moves while
the antibody is fixed. A different task: never pooled with the antibody-side
results, never in the main family of tests. Reported because it is the one place
to ask whether the feature recipe transfers across the interface, and because it
has 13 independent structures against the antibody side's seven.

Chemistry and composition carry over unchanged; likelihood and embeddings come
from ESM-C; the antibody-specific blocks are dropped as undefined here.
"""
from __future__ import annotations

import logging

import pandas as pd

from abbind import artifacts, paths
from abbind.config import load_config
from abbind.data import astar
from abbind.experiments import evaluate
from abbind.features import antigen, assemble, composition, substitution
from abbind.splits import leave_one_group_out

log = logging.getLogger(__name__)
BASE_BLOCKS = ("substitution", "composition")
BASELINES = {
    "zero_shot_llr": "llr_sum",
    "blosum62": "blosum62_sum",
    "physicochem_hydropathy": "d_hydropathy_absmax",
    "physicochem_volume": "d_volume_absmax",
    "mutation_count": "n_mut:neg",
}


def prepare(config, min_depth: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """-> (work, rejected). Deduplicated by (structure, mutation), then depth-gated."""
    min_depth = config.min_depth if min_depth is None else min_depth
    resolved, rejected = astar.resolve_antigen(astar.antigen_side(astar.load_raw()))
    if resolved.empty:
        return resolved, rejected
    # Repeated measurements of one variant are averaged, as on the antibody side.
    collapsed = (
        resolved.groupby(["pdb", "muts"], as_index=False)
        .agg(pkd=("pkd", "mean"), n_replicates=("pkd", "size"),
             n_mut=("n_mut", "first"), antigen_mut=("antigen_mut", "first"),
             antigen_wt=("antigen_wt", "first"),
             antigen_chain=("antigen_chain", "first"))
    )
    depth = collapsed.groupby("pdb")["pkd"].transform("size")
    return collapsed[depth >= min_depth].reset_index(drop=True), rejected


def build_blocks(work: pd.DataFrame, config, runner=None, reductions=antigen.REDUCTIONS) -> dict:
    from abbind.plm import ESMC

    runner = runner or ESMC()
    blocks = {
        "substitution": substitution.build(work["muts"]),
        "composition": composition.build(work["muts"], include_chain_indicators=False),
        assemble.LIKELIHOOD_BLOCK: antigen.build_likelihood(work, runner),
    }
    cache = antigen.encode_all(
        list(work["antigen_mut"]) + list(work["antigen_wt"]), runner
    )
    for reduction in reductions:
        blocks[f"{assemble.EMBEDDING_BLOCK}:{reduction}"] = antigen.build_embeddings(
            work, runner, reduction, neighbourhood=config.neighbourhood, cache=cache
        )
    return blocks


def run(config=None, reductions=antigen.REDUCTIONS, families=None,
        inner_folds: int | None = None, n_candidates: int | None = None) -> dict:
    config = config or load_config()
    paths.ensure_writable_dirs()
    families = families or list(config.families)
    inner_folds = config.inner_folds if inner_folds is None else inner_folds
    n_candidates = config.n_candidates if n_candidates is None else n_candidates

    work, rejected = prepare(config)
    stamp = {"settings_hash": config.settings_hash, "inner_folds": inner_folds,
             "n_candidates": n_candidates}
    artifacts.write_table(rejected, paths.TABLES / "e6_antigen_rejected.csv", stamp)
    if work.empty:
        return {"work": work, "rejected": rejected}

    groups = work["pdb"].to_numpy()
    y = work["pkd"].to_numpy(dtype=float)
    log.info("antigen arm: %d rows, %d structures", len(work), len(set(groups)))
    blocks = build_blocks(work, config, reductions=reductions)
    arm_spec = assemble.arms(reductions, base_blocks=BASE_BLOCKS)
    folds = list(leave_one_group_out(groups))

    checkpoints = paths.INTERIM / "e6_checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    records = []
    for arm, wanted in arm_spec.items():
        target = checkpoints / f"{arm.replace(':', '-')}.csv"
        if target.is_file():
            records.append(pd.read_csv(target))
            continue
        table = evaluate.evaluate_folds(
            assemble.combine(blocks, wanted), y, groups, folds, families,
            config.seed, inner_folds=inner_folds, n_candidates=n_candidates,
            k_values=config.topk,
        )
        if table.empty:
            continue
        table.insert(0, "arm", arm)
        artifacts.write_table(table, target, stamp)
        records.append(table)
        log.info("antigen %s done (%d rows)", arm, len(table))

    combined = pd.concat(records, ignore_index=True)
    artifacts.write_table(combined, paths.TABLES / "e6_antigen_per_fold.csv", stamp)
    summary = evaluate.summarise(combined, by=("arm", "family"),
                                 resamples=config.bootstrap_resamples, seed=config.seed)
    artifacts.write_table(summary, paths.TABLES / "e6_antigen_summary.csv", stamp)

    everything = assemble.combine(blocks, list(blocks))
    baselines = evaluate.evaluate_baselines(everything, y, groups, BASELINES,
                                            k_values=config.topk)
    artifacts.write_table(baselines, paths.TABLES / "e6_antigen_baselines.csv", stamp)

    reference = evaluate.evaluate_reference_folds(
        assemble.combine(blocks, arm_spec["tabular+llr"]), y, groups, folds,
        config.seed, k_values=config.topk,
    )
    artifacts.write_table(reference, paths.TABLES / "e6_antigen_reference.csv", stamp)

    return {"per_fold": combined, "summary": summary, "baselines": baselines,
            "reference": reference, "n_rows": len(work),
            "n_structures": len(set(groups))}
