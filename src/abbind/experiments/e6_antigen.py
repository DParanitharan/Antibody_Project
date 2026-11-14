"""E6: the antigen-side arm, reported separately from everything else.

These A*STAR rows mutate the antigen, not the antibody, so the target moves while
the antibody is fixed. A different task: never pooled with the antibody-side
results, never in the main family of tests. Reported because it is the one place
to ask whether the feature recipe transfers across the interface, and because it
has 8 independent units against the antibody side's seven.

The unit is the antigen group, not the accession: 13 accessions cluster to 8
groups at the same 0.80 threshold the antibody side uses, because three are
anti-lysozyme with a byte-identical antigen. Grouping by accession would train
on the antigen under test (A-15).

Chemistry and composition carry over unchanged; likelihood and embeddings come
from ESM-C; the antibody-specific blocks are dropped as undefined here.
"""
from __future__ import annotations

import logging

import pandas as pd

from abbind import artifacts, paths
from abbind.config import load_config, load_manifest
from abbind.data import astar, grouping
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
    """-> (work, rejected). Deduplicated, censoring-purged, depth-gated, grouped.

    ``antigen_group`` clusters accessions by antigen sequence on the same
    measure and threshold the antibody side uses. Three of these structures are
    anti-lysozyme and share a byte-identical antigen, so leaving one accession
    out would train on the same target it tests, exactly the ``1bj1``/``1cz8``
    case the antibody side merges.
    """
    min_depth = config.min_depth if min_depth is None else min_depth
    resolved, rejected = astar.resolve_antigen(astar.antigen_side(astar.load_raw()))
    if resolved.empty:
        return resolved, rejected
    resolved, censored = astar.purge_censored(resolved, config.censoring_share)
    if censored:
        log.info("antigen arm: detection ceiling purged in %s", sorted(censored))
    # Repeated measurements of one variant are averaged, as on the antibody side.
    collapsed = (
        resolved.groupby(["pdb", "muts"], as_index=False)
        .agg(pkd=("pkd", "mean"), n_replicates=("pkd", "size"),
             n_mut=("n_mut", "first"), antigen_mut=("antigen_mut", "first"),
             antigen_wt=("antigen_wt", "first"),
             antigen_chain=("antigen_chain", "first"))
    )
    depth = collapsed.groupby("pdb")["pkd"].transform("size")
    work = collapsed[depth >= min_depth].reset_index(drop=True)
    if work.empty:
        return work, rejected
    sequences = {str(pdb): part["antigen_wt"].iloc[0]
                 for pdb, part in work.groupby("pdb")}
    clusters = grouping.cluster(sequences, config.kmer, config.group_threshold)
    work["antigen_group"] = [clusters[str(pdb)] for pdb in work["pdb"]]
    return work, rejected


def build_blocks(work: pd.DataFrame, config, runner=None, reductions=antigen.REDUCTIONS) -> dict:
    # Imported here, not at module scope: this is the only path that needs torch.
    from abbind.plm import ESMC

    runner = runner or ESMC(checkpoint=config.antigen.checkpoint)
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


def run(config=None, manifest=None, reductions=antigen.REDUCTIONS, families=None,
        inner_folds: int | None = None, n_candidates: int | None = None) -> dict:
    config = config or load_config()
    manifest = manifest or load_manifest()
    paths.ensure_writable_dirs()
    families = families or list(config.families)
    settings = config.run("e6")
    inner_folds = settings["inner_folds"] if inner_folds is None else inner_folds
    n_candidates = settings["n_candidates"] if n_candidates is None else n_candidates

    work, rejected = prepare(config)
    stamp = artifacts.run_stamp(config.settings_hash, inner_folds=inner_folds,
                                n_candidates=n_candidates)
    artifacts.write_table(rejected, paths.TABLES / "e6_antigen_rejected.csv", stamp)
    if work.empty:
        return {"work": work, "rejected": rejected}

    # The gate applies here too: slide and README both claim the manifest gates
    # modelling, and until now the antigen arm was gated on depth alone.
    manifest.assert_admitted("astar_antigen", work["pdb"].unique())
    groups = work["antigen_group"].to_numpy()
    y = work["pkd"].to_numpy(dtype=float)
    log.info("antigen arm: %d rows, %d structures, %d independent antigen groups",
             len(work), work["pdb"].nunique(), len(set(groups)))
    blocks = build_blocks(work, config, reductions=reductions)
    arm_spec = assemble.arms(reductions, base_blocks=BASE_BLOCKS)
    folds = list(leave_one_group_out(groups))

    checkpoints = paths.INTERIM / "e6_checkpoints" / artifacts.settings_hash(
        config.settings_hash, inner_folds, n_candidates, tuple(families),
        tuple(reductions))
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
            k_values=config.topk, min_group_for_topk=config.min_depth_topk,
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
    baselines = evaluate.evaluate_baselines(
        everything, y, groups, BASELINES, k_values=config.topk,
        min_group_for_topk=config.min_depth_topk)
    artifacts.write_table(baselines, paths.TABLES / "e6_antigen_baselines.csv", stamp)

    reference = evaluate.evaluate_reference_folds(
        assemble.combine(blocks, arm_spec["tabular+llr"]), y, groups, folds,
        config.seed, k_values=config.topk,
        min_group_for_topk=config.min_depth_topk,
    )
    artifacts.write_table(reference, paths.TABLES / "e6_antigen_reference.csv", stamp)

    return {"per_fold": combined, "summary": summary, "baselines": baselines,
            "reference": reference, "n_rows": len(work),
            "n_structures": int(work["pdb"].nunique()),
            "n_groups": len(set(groups))}
