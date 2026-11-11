"""E5: the LambdaMART reference, reported on top-k.

Not a fourth family. The three families predict an affinity and are scored by
rank correlation; this one optimises ranking directly, so it answers the product
question --- are the candidates you would actually order enriched for binders.
The pre-registration reads top-k from it and leaves its Spearman as context.

It carries no inner complexity search, so one fold costs one fit.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from abbind import artifacts, metrics, models, paths, pipeline, splits
from abbind.config import load_config, load_manifest
from abbind.experiments import e1_abbibench, e2_astar, evaluate
from abbind.features import assemble

log = logging.getLogger(__name__)


def _score(blocks, arm_spec, y, rungs, config, label: str) -> pd.DataFrame:
    records = []
    for rung, (groups, folds) in rungs.items():
        for arm, wanted in arm_spec.items():
            table = evaluate.evaluate_reference_folds(
                assemble.combine(blocks, wanted), y, groups, folds,
                config.seed, k_values=config.topk,
                min_group_for_topk=config.min_depth_topk,
            )
            if table.empty:
                continue
            table.insert(0, "rung", rung)
            table.insert(1, "arm", arm)
            records.append(table)
            log.info("%s %s %s done (%d rows)", label, rung, arm, len(table))
    return pd.concat(records, ignore_index=True) if records else pd.DataFrame()


def run_astar(config, manifest, reductions) -> pd.DataFrame:
    work = pipeline.load_prepared_astar()
    manifest.assert_admitted("astar", work["pdb"].unique())
    blocks = e2_astar.build_blocks(work, config, reductions=reductions)
    rungs = {
        rung: (work[column].to_numpy(),
               list(splits.leave_one_group_out(work[column].to_numpy())))
        for rung, column in (("R5a", "system_group"), ("R5b", "antigen_group"))
    }
    return _score(blocks, assemble.arms(reductions, include_cdr=True),
                  work["pkd"].to_numpy(dtype=float), rungs, config, "astar")


def run_abbibench(config, manifest, reductions, subsample, folds: int) -> pd.DataFrame:
    work = pd.read_parquet(paths.INTERIM / "abbibench.parquet")
    manifest.assert_admitted("abbibench", work["system"].unique())
    blocks = e1_abbibench.build_blocks(work, config, manifest, reductions=reductions)
    kept = pipeline.subsample_index(work, "system", subsample, config.seed)
    work = work.loc[kept]
    blocks = {name: block.loc[kept] for name, block in blocks.items()}

    groups = work["system"].to_numpy()
    thresholds = splits.order_thresholds(
        work["n_mut"], work["system"], config.r3_threshold_quantile,
        config.r3_min_train_rows, config.r3_min_test_rows)
    train, test = splits.unseen_order_split(work["n_mut"], work["system"], thresholds)
    rungs = {
        "R1": (groups, [(tr, te, f"R1:{i}") for i, (tr, te) in
                        enumerate(splits.random_split(len(work), folds, config.seed))]),
        "R2": (groups, [(tr, te, f"R2:{i}") for i, (tr, te) in
                        enumerate(splits.unseen_combination_split(
                            work["muts"], folds, config.seed))]),
        "R3": (groups, [(train, test, "R3:0")]),
    }
    return _score(blocks, assemble.arms(reductions, include_cdr=False),
                  work["score"].to_numpy(dtype=float), rungs, config, "abbibench")


# Wider than config.topk on purpose: at R3 a group holds over a thousand rows,
# where precision at 5 is zero for almost any model. Diagnostic only, never
# reported as the product metric.
DIAGNOSTIC_K = (5, 10, 50, 100, 200)


def r3_top_of_list(config, manifest, reductions, subsample: int | None) -> pd.DataFrame:
    """Why R3's enrichment is zero: a metric floor, or real failure at the top.

    Enrichment across a wide k, alongside where the true best five actually
    landed, which separates the two explanations.
    """
    work = pd.read_parquet(paths.INTERIM / "abbibench.parquet")
    manifest.assert_admitted("abbibench", work["system"].unique())
    blocks = e1_abbibench.build_blocks(work, config, manifest, reductions=reductions)
    kept = pipeline.subsample_index(work, "system", subsample, config.seed)
    work = work.loc[kept]
    blocks = {name: block.loc[kept] for name, block in blocks.items()}

    y = work["score"].to_numpy(dtype=float)
    groups = work["system"].to_numpy()
    thresholds = splits.order_thresholds(
        work["n_mut"], work["system"], config.r3_threshold_quantile,
        config.r3_min_train_rows, config.r3_min_test_rows)
    train, test = splits.unseen_order_split(work["n_mut"], work["system"], thresholds)

    records = []
    for arm, wanted in assemble.arms(reductions, include_cdr=False).items():
        clean, _, _ = assemble.impute(assemble.combine(blocks, wanted))
        matrix = clean.to_numpy(dtype=float)
        model, _ = models.fit_lambdamart(matrix[train], y[train], groups[train],
                                         config.seed)
        predicted = np.asarray(model.predict(matrix[test]), dtype=float)
        for group in np.unique(groups[test]):
            mask = groups[test] == group
            truth, guess = y[test][mask], predicted[mask]
            ranks = metrics.predicted_ranks_of_true_top_k(truth, guess, 5)
            median = float(np.median(ranks)) if len(ranks) else float("nan")
            records.append({
                "arm": arm, "group": str(group), "n": int(mask.sum()),
                "spearman": metrics.spearman(truth, guess),
                **{f"enrichment_at_{k}": metrics.enrichment_at_k(truth, guess, k)
                   for k in DIAGNOSTIC_K},
                "best_rank_of_true_top_5": int(ranks[0]) if len(ranks) else -1,
                "median_rank_of_true_top_5": median,
                "top_5_reach_percentile": median / mask.sum() * 100,
            })
        log.info("r3 top-of-list %s done", arm)
    return pd.DataFrame(records)


def run(config=None, manifest=None,
        reductions=("whole_absolute", "whole_delta", "local_delta"),
        subsample: int | None = None, folds: int | None = None) -> dict:
    config = config or load_config()
    manifest = manifest or load_manifest()
    paths.ensure_writable_dirs()
    settings = config.run("e5")
    subsample = settings["subsample_per_system"] if subsample is None else subsample
    folds = settings["folds"] if folds is None else folds
    stamp = artifacts.run_stamp(config.settings_hash,
                                subsample_per_system=subsample or 0, folds=folds)

    out = {}
    for name, table in (
        ("astar", run_astar(config, manifest, reductions)),
        ("abbibench", run_abbibench(config, manifest, reductions, subsample, folds)),
    ):
        if table.empty:
            continue
        artifacts.write_table(table, paths.TABLES / f"e5_reference_{name}.csv", stamp)
        summary = (
            table.groupby(["rung", "arm"], as_index=False)
            .agg(n_groups=("spearman", lambda s: int(np.isfinite(s).sum())),
                 mean_spearman=("spearman", "mean"),
                 **{f"mean_enrichment_at_{k}": (f"enrichment_at_{k}", "mean")
                    for k in config.topk})
        )
        artifacts.write_table(summary, paths.TABLES / f"e5_reference_{name}_summary.csv",
                              stamp)
        out[name] = {"per_fold": table, "summary": summary}

    diagnostic = r3_top_of_list(config, manifest, reductions, subsample)
    if not diagnostic.empty:
        artifacts.write_table(diagnostic, paths.TABLES / "e5_r3_top_of_list.csv", stamp)
        out["r3_top_of_list"] = diagnostic
    return out
