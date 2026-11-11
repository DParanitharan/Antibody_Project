"""E3: transfer, AbBiBench -> A*STAR at k adapted rows. R6 is k = 0.

The commercial claim: deep characterisation of a few systems transfers to an
unseen complex. Falsified if R5+k fails to exceed R5+0 by the pre-registered 0.10.

For elastic net the transfer is exact, and ``lam -> inf`` and ``lam = 0`` give R6
and the from-scratch control off one estimator. Tree families have no coefficient
vector to pull toward, so there transfer is pooled training with target rows
up-weighted: cruder, no clean control, and the difference is reported.

Results split heavy-only against light-involving test rows, because the source is
~75% heavy-varying while A*STAR is 61% light-involving and a pooled number would
hide which half any gain came from.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from abbind import artifacts, metrics, models, paths, pipeline, splits
from abbind.config import load_config, load_manifest
from abbind.experiments import e1_abbibench, e2_astar
from abbind.features import assemble
from abbind.mutations import parse_tokens

log = logging.getLogger(__name__)


def chain_involvement(muts: str) -> str:
    """`heavy_only` or `light_involving`, for the stratified report."""
    chains = {chain for chain, _, _, _ in parse_tokens(muts)}
    return "heavy_only" if chains == {"H"} else "light_involving"


def _align(source: pd.DataFrame, target: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Restrict both sides to their shared columns, in one fixed order.

    Column j must mean the same thing on both sides: a silently reordered matrix
    gives a wrong model without failing.
    """
    shared = [c for c in source.columns if c in set(target.columns)]
    if not shared:
        raise ValueError("source and target share no feature columns")
    return source.loc[:, shared], target.loc[:, shared]


def run(config=None, manifest=None, source_subsample: int | None = None,
        reductions=("whole_absolute", "whole_delta", "local_delta"),
        arms: tuple[str, ...] | None = None) -> dict:
    """Transfer every shared arm from AbBiBench to A*STAR.

    Source blocks are built on the full frame and sliced after: the embedding
    cache is keyed by row count, so subsampling first would rebuild it.
    """
    config = config or load_config()
    manifest = manifest or load_manifest()
    paths.ensure_writable_dirs()
    if source_subsample is None:
        source_subsample = config.run("e3")["source_subsample_per_system"]

    target = pipeline.load_prepared_astar()
    source = pd.read_parquet(paths.INTERIM / "abbibench.parquet")

    target_blocks = e2_astar.build_blocks(target, config, reductions=reductions)
    source_blocks = e1_abbibench.build_blocks(source, config, manifest, reductions=reductions)
    kept = pipeline.subsample_index(source, "system", source_subsample, config.seed)
    source = source.loc[kept]
    source_blocks = {name: block.loc[kept] for name, block in source_blocks.items()}

    groups = target["system_group"].to_numpy()
    y_target = target["pkd"].to_numpy(dtype=float)
    y_source = models.apply_normaliser(
        source["score"].to_numpy(dtype=float),
        source["system"].to_numpy(),
        models.within_group_normaliser(source["score"].to_numpy(dtype=float),
                                      source["system"].to_numpy()),
    )
    involvement = target["muts"].map(chain_involvement).to_numpy()

    arm_spec = assemble.arms(reductions, include_cdr=False)
    selected = list(arm_spec) if arms is None else list(arms)
    unknown = set(selected) - set(arm_spec)
    if unknown:
        raise ValueError(f"unknown arms {sorted(unknown)}")

    records = []
    for arm in selected:
        wanted = arm_spec[arm]
        Xs_raw = assemble.combine(source_blocks, wanted)
        Xt_raw = assemble.combine(target_blocks, wanted)
        Xs, Xt = _align(Xs_raw, Xt_raw)
        # The source is the training data, so its medians fill the target.
        # Imputing the target from itself would let held-out complexes set the
        # fill values, which is the one place this pipeline broke its own rule.
        Xs, source_fills, _ = assemble.impute(Xs)
        Xt, _, _ = assemble.impute(Xt, source_fills)
        Xs, Xt = _align(Xs, Xt)

        source_coef, source_intercept, scaler = models.fit_source(
            Xs.to_numpy(dtype=float), y_source, config.seed
        )
        matrix = Xt.to_numpy(dtype=float)

        for k in config.transfer_k:
            for adapt, test, name in splits.transfer_split(groups, k, config.seed):
                if len(test) < 5:
                    continue
                # The source model needs no fitting: lam -> inf is its
                # coefficients unchanged, so it is built rather than fitted.
                fitted = {"source_only": (
                    models.TransferFit(source_coef.copy(), source_intercept,
                                       float("inf"), scaler), float("inf"))}
                if k:
                    stats = models.within_group_normaliser(y_target[adapt], groups[adapt])
                    y_adapt = models.apply_normaliser(y_target[adapt], groups[adapt], stats)
                    lam = models.select_transfer_lambda(
                        matrix[adapt], y_adapt, source_coef, source_intercept, scaler)
                    fitted["transfer"] = (models.fit_transfer(
                        matrix[adapt], y_adapt, source_coef, source_intercept,
                        scaler, lam), lam)
                    fitted["from_scratch"] = (models.fit_transfer(
                        matrix[adapt], y_adapt, source_coef, source_intercept,
                        scaler, 0.0), 0.0)
                for label, (fit, lam) in fitted.items():
                    predicted = fit.predict(matrix[test])
                    for subset, mask in (("all", np.ones(len(test), bool)),
                                         ("heavy_only", involvement[test] == "heavy_only"),
                                         ("light_involving",
                                          involvement[test] == "light_involving")):
                        if mask.sum() < 5:
                            continue
                        index = np.flatnonzero(mask)
                        records.append({
                            "arm": arm, "k": k, "estimator": label, "fold": str(name),
                            "subset": subset, "n_test": int(mask.sum()), "lam": lam,
                            "spearman": metrics.spearman(y_target[test][index],
                                                         predicted[index]),
                            "enrichment_at_5": metrics.enrichment_at_k(
                                y_target[test][index], predicted[index], 5),
                        })
        log.info("transfer %s done", arm)

    table = pd.DataFrame(records)
    stamp = artifacts.run_stamp(config.settings_hash,
                                source_subsample_per_system=source_subsample or 0)
    artifacts.write_table(table, paths.TABLES / "e3_transfer_per_fold.csv", stamp)

    summary = (
        table.groupby(["arm", "k", "estimator", "subset"], as_index=False)
        .agg(n_groups=("spearman", lambda s: int(np.isfinite(s).sum())),
             mean_spearman=("spearman", "mean"),
             sd_spearman=("spearman", "std"),
             median_lam=("lam", "median"),
             mean_enrichment_at_5=("enrichment_at_5", "mean"))
    )
    artifacts.write_table(summary, paths.TABLES / "e3_transfer_summary.csv", stamp)
    return {"per_fold": table, "summary": summary}
