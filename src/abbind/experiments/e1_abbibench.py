"""E1: AbBiBench, rungs R1 (random), R2 (unseen combination), R3 (unseen order).

R2 is the only rung tuned on. R1 is a control, never tuned on, since
near-duplicate variants land on both sides of a random split.

R3 runs in both reference frames: in the germline frame ``4fqi_h3`` is wholly
floor-censored below five somatic mutations, so failing to extrapolate there
cannot be told apart from training on non-binders.
"""
from __future__ import annotations

import logging

import pandas as pd
from scipy.stats import spearmanr

from abbind import artifacts, mutations, paths, pipeline, plm, splits
from abbind.config import load_config, load_manifest
from abbind.data import abbibench
from abbind.experiments import evaluate
from abbind.features import assemble, embeddings

log = logging.getLogger(__name__)

BASELINES = {
    "zero_shot_llr": "llr_sum",
    "blosum62": "blosum62_sum",
    "physicochem_hydropathy": "d_hydropathy_absmax",
    "physicochem_volume": "d_volume_absmax",
    "mutation_count": "n_mut:neg",
}


def _cache_path(reduction: str, spec, n_rows: int, neighbourhood: int):
    key = artifacts.settings_hash(
        reduction, spec.model_id, spec.checkpoint, spec.layer, spec.pooling,
        n_rows, neighbourhood,
    )
    return paths.EMBEDDING_CACHE / f"abbibench_{reduction}_{key}.parquet"


def embedding_block(work: pd.DataFrame, runner, reduction: str, config,
                    shard_rows: int = 8000) -> pd.DataFrame:
    """Build or reuse one reduction. Cached by model identity, not by sequence.

    Sharded so a run that dies keeps the shards already finished: this is the
    only expensive step in the project.
    """
    target = _cache_path(reduction, config.antibody, len(work), config.neighbourhood)
    if target.is_file():
        log.info("reusing cached %s from %s", reduction, target.name)
        return pd.read_parquet(target).set_index(work.index)

    shard_dir = target.with_suffix("")
    shard_dir.mkdir(parents=True, exist_ok=True)
    pieces = []
    for start in range(0, len(work), shard_rows):
        shard = shard_dir / f"{start:08d}.parquet"
        if shard.is_file():
            pieces.append(pd.read_parquet(shard))
            continue
        slice_ = work.iloc[start : start + shard_rows]
        log.info("%s shard %d-%d of %d", reduction, start, start + len(slice_), len(work))
        frame = embeddings.build(
            slice_, runner, reduction, neighbourhood=config.neighbourhood,
            batch_size=config.batch_size,
        )
        artifacts.write_parquet(frame.reset_index(drop=True), shard)
        pieces.append(frame.reset_index(drop=True))

    combined = pd.concat(pieces, ignore_index=True)
    artifacts.write_parquet(combined, target)
    for shard in shard_dir.glob("*.parquet"):
        shard.unlink()
    shard_dir.rmdir()
    return combined.set_index(work.index)


def build_blocks(work: pd.DataFrame, config, manifest, runner=None,
                 reductions=("local_delta",)) -> dict:
    """Feature blocks for AbBiBench. CDR membership is absent by design."""
    runner = runner or plm.AbLang2(batch_size=config.batch_size)
    contacts = pipeline.abbibench_contacts(manifest)
    blocks = pipeline.build_tabular_blocks(
        work, contacts, include_cdr=False,
        include_chain_indicators=config.include_chain_indicators,
    )
    log_probs = {
        system: runner.log_probs(group.iloc[0]["vh_wt"], group.iloc[0]["vl_wt"])
        for system, group in work.groupby("system")
    }
    blocks[assemble.LIKELIHOOD_BLOCK] = pd.DataFrame([
        mutations.aggregate_llr(mutations.llr_per_mutation(row["muts"], *log_probs[row["system"]]))
        for _, row in work.iterrows()
    ], index=work.index)
    for reduction in reductions:
        blocks[f"{assemble.EMBEDDING_BLOCK}:{reduction}"] = embedding_block(
            work, runner, reduction, config
        )
    return blocks


def run(config=None, manifest=None, reductions=None, families=None,
        folds: int | None = None, subsample: int | None = None,
        inner_folds: int | None = None,
        n_candidates: int | None = None,
        arms: tuple[str, ...] | None = None, aggregate: bool = True) -> dict:
    """Run R1, R2 and R3 for every arm and family.

    Every run setting defaults to ``config.run("e1")`` rather than to a literal,
    so this reproduces the committed tables with no arguments. Pass 0 for
    ``subsample`` to use every row.

    ``subsample`` caps rows per system and is recorded in the result, so a number
    can never be read as coming from the full data. It also rebalances training,
    otherwise 64% one system while the metric averages over six.

    Blocks are built on the full frame and sliced after: the embedding cache is
    keyed by row count, so subsampling first would miss it.

    ``arms`` takes a slice of the grid and ``aggregate=False`` suppresses the
    combined tables, so several processes can split the work. Partitioning is
    static, so no locking is needed; a final pass with neither argument reads
    every checkpoint and writes the tables.
    """
    config = config or load_config()
    manifest = manifest or load_manifest()
    paths.ensure_writable_dirs()
    families = families or list(config.families)
    settings = config.run("e1")
    reductions = tuple(settings["reductions"]) if reductions is None else reductions
    folds = settings["folds"] if folds is None else folds
    subsample = settings["subsample_per_system"] if subsample is None else subsample
    inner_folds = settings["inner_folds"] if inner_folds is None else inner_folds
    n_candidates = settings["n_candidates"] if n_candidates is None else n_candidates

    work = pd.read_parquet(paths.INTERIM / "abbibench.parquet")
    manifest.assert_admitted("abbibench", work["system"].unique())
    blocks = build_blocks(work, config, manifest, reductions=reductions)
    kept = pipeline.subsample_index(work, "system", subsample, config.seed)
    work = work.loc[kept]
    blocks = {name: block.loc[kept] for name, block in blocks.items()}

    y = work["score"].to_numpy(dtype=float)
    groups = work["system"].to_numpy()
    arm_spec = assemble.arms(reductions, include_cdr=False)
    if arms is not None:
        missing = set(arms) - set(arm_spec)
        if missing:
            raise ValueError(f"unknown arms {sorted(missing)}")
        arm_spec = {name: arm_spec[name] for name in arms}

    rungs = {
        "R1": list(splits.random_split(len(work), folds, config.seed)),
        "R2": list(splits.unseen_combination_split(work["muts"], folds, config.seed)),
    }
    thresholds = splits.order_thresholds(
        work["n_mut"], groups, config.r3_threshold_quantile,
        config.r3_min_train_rows, config.r3_min_test_rows)
    log.info("R3 per-system thresholds: %s", thresholds)
    rungs["R3"] = [splits.unseen_order_split(work["n_mut"], groups, thresholds)]

    stamp = artifacts.run_stamp(
        config.settings_hash, subsample_per_system=subsample or 0, folds=folds,
        inner_folds=inner_folds, n_candidates=n_candidates,
        r3_thresholds=";".join(f"{k}<={v}" for k, v in sorted(thresholds.items())))
    # The run parameters are in the directory name, so a checkpoint written under
    # one setting can never be resumed under another.
    # The reduction set is deliberately not in the key: an arm names the blocks
    # it uses, so its result is the same whichever other reductions were built.
    # Leaving it out lets each worker load only the cache its own arms need.
    checkpoints = paths.INTERIM / "e1_checkpoints" / artifacts.settings_hash(
        config.settings_hash, subsample or 0, folds, inner_folds, n_candidates,
        tuple(families),
    )
    checkpoints.mkdir(parents=True, exist_ok=True)

    records = []
    for rung, pairs in rungs.items():
        # The metric groups by system, not by fold: the ranking is within-complex.
        folds_named = [(tr, te, f"{rung}:{i}") for i, (tr, te) in enumerate(pairs)]
        for arm, wanted in arm_spec.items():
            target = checkpoints / f"{rung}_{arm.replace(':', '-')}.csv"
            if target.is_file():
                records.append(pd.read_csv(target))
                log.info("resuming %s %s from checkpoint", rung, arm)
                continue
            X = assemble.combine(blocks, wanted)
            table = evaluate.evaluate_folds(
                X, y, groups, folds_named, families, config.seed,
                inner_folds=inner_folds, n_candidates=n_candidates,
                k_values=config.topk, min_group_for_topk=config.min_depth_topk,
            )
            if table.empty:
                continue
            table.insert(0, "rung", rung)
            table.insert(1, "arm", arm)
            artifacts.write_table(table, target, stamp)
            records.append(table)
            log.info("%s %s done (%d rows)", rung, arm, len(table))

    if not aggregate:
        return {"per_fold": pd.concat(records, ignore_index=True) if records
                else pd.DataFrame(), "aggregated": False,
                "arms": list(arm_spec), "n_rows": len(work)}

    combined = pd.concat(records, ignore_index=True)
    artifacts.write_table(combined, paths.TABLES / "e1_abbibench_per_fold.csv", stamp)
    summary = evaluate.summarise(
        combined, by=("rung", "arm", "family"),
        resamples=config.bootstrap_resamples, seed=config.seed,
    )
    artifacts.write_table(summary, paths.TABLES / "e1_abbibench_summary.csv", stamp)

    everything = assemble.combine(blocks, list(blocks))
    baselines = evaluate.evaluate_baselines(
        everything, y, groups, BASELINES, k_values=config.topk,
        min_group_for_topk=config.min_depth_topk)
    artifacts.write_table(baselines, paths.TABLES / "e1_abbibench_baselines.csv", stamp)
    baseline_summary = evaluate.summarise(
        baselines, by=("baseline",), resamples=config.bootstrap_resamples, seed=config.seed
    )
    artifacts.write_table(baseline_summary,
                          paths.TABLES / "e1_abbibench_baseline_summary.csv", stamp)

    peeking = pd.concat(
        [evaluate.evaluate_peeking_baselines(
            work["muts"], y, groups,
            [(tr, te, f"{rung}:{i}") for i, (tr, te) in enumerate(pairs)],
            k_values=config.topk, min_group_for_topk=config.min_depth_topk,
        ).assign(rung=rung) for rung, pairs in rungs.items()],
        ignore_index=True)
    artifacts.write_table(peeking, paths.TABLES / "e1_abbibench_peeking_baselines.csv",
                          stamp)
    peeking_summary = evaluate.summarise(
        peeking, by=("rung", "baseline"), resamples=config.bootstrap_resamples,
        seed=config.seed)
    artifacts.write_table(peeking_summary,
                          paths.TABLES / "e1_abbibench_peeking_summary.csv", stamp)

    leak = pipeline.leakage_probe_table(blocks, work["system"])
    artifacts.write_table(leak.reset_index(names="feature"),
                          paths.TABLES / "e1_leakage_probe.csv", stamp)

    ceiling = antigen_subtype_ceiling()
    artifacts.write_table(pd.DataFrame([ceiling]),
                          paths.TABLES / "e1_r4_ceiling.csv", stamp)

    return {"per_fold": combined, "summary": summary, "baselines": baseline_summary,
            "peeking_baselines": peeking_summary, "leakage": leak,
            "n_rows": len(work), "subsample": subsample}


def antigen_subtype_ceiling() -> dict:
    """R4's replacement: the raw label correlation between the two subtypes.

    ``4fqi_h1`` and ``4fqi_h3`` share heavy-chain sequences exactly and every
    feature here is antibody-only, so a model trained on one predicts the other
    identically. The score is pinned to this correlation, a property of the data.
    """
    h1 = abbibench.load_system_table("4fqi_h1")
    h3 = abbibench.load_system_table("4fqi_h3")
    merged = h1.merge(h3, on="heavy_chain_seq", suffixes=("_h1", "_h3"))
    uncensored = merged[
        (merged["binding_score_h1"] > h1["binding_score"].min())
        & (merged["binding_score_h3"] > h3["binding_score"].min())
    ]
    return {
        "shared_heavy_chains": len(merged),
        "shared_uncensored": len(uncensored),
        "spearman_h1_h3": float(
            spearmanr(uncensored["binding_score_h1"], uncensored["binding_score_h3"]).statistic
        ),
    }
