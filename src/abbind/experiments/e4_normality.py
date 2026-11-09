"""E4: does evolutionary normality predict improving mutations? Trains nothing.

The hypothesis is a sign flip, not uniform failure: implausible-looking changes
should be the ones that improve an already-optimised antibody, since evolution
had no reason to find them.

Two controls are mandatory. Improving mutations span a narrower effect-size range
than destroying ones, and narrow ranges are harder to rank for any method, so the
tails are magnitude-matched first. And the primary analysis is the per-structure
paired comparison, not a pooled tail correlation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from abbind import artifacts, metrics, mutations, paths, pipeline, plm
from abbind.config import load_config, load_manifest


def wild_type_pkd(resolved: pd.DataFrame, raw: pd.DataFrame) -> dict[str, float]:
    """pKd of each structure's own wild-type row, where the file carries one."""
    wt = raw[raw["Condition"].str.upper() == "WT"]
    return {
        str(pdb): float(-np.log10(group["Affinity"].iloc[0]))
        for pdb, group in wt.groupby("PDB")
        if pdb in set(resolved["pdb"])
    }


def magnitude_matched(frame: pd.DataFrame, seed: int, bins: int = 8) -> pd.DataFrame:
    """Subsample so improvers and destroyers share an |effect| distribution."""
    rng = np.random.default_rng(seed)
    frame = frame.copy()
    frame["abs_bin"] = pd.qcut(frame["abs_delta"], bins, labels=False, duplicates="drop")
    kept = []
    for _, part in frame.groupby("abs_bin"):
        up = part[part["delta"] > 0]
        down = part[part["delta"] < 0]
        n = min(len(up), len(down))
        if n == 0:
            continue
        kept.append(up.sample(n, random_state=int(rng.integers(1 << 31))))
        kept.append(down.sample(n, random_state=int(rng.integers(1 << 31))))
    return pd.concat(kept, ignore_index=True) if kept else frame.iloc[:0]


def run(config=None, manifest=None) -> dict:
    config = config or load_config()
    manifest = manifest or load_manifest()
    paths.ensure_writable_dirs()

    from abbind.data import astar

    resolved = pipeline.load_prepared_astar()
    raw = astar.load_raw()
    reference = wild_type_pkd(resolved, raw)

    runner = plm.AbLang2(batch_size=config.batch_size)
    log_probs = {
        str(pdb): runner.log_probs(group.iloc[0]["vh_wt"], group.iloc[0]["vl_wt"])
        for pdb, group in resolved.groupby("pdb")
    }

    rows = []
    for _, row in resolved.iterrows():
        pdb = str(row["pdb"])
        if pdb not in reference:
            continue
        values = mutations.llr_per_mutation(row["muts"], *log_probs[pdb])
        rows.append({
            "pdb": pdb,
            "n_mut": int(row["n_mut"]),
            "delta": float(row["pkd"] - reference[pdb]),
            "llr_sum": float(values.sum()),
        })
    frame = pd.DataFrame(rows)
    frame["abs_delta"] = frame["delta"].abs()
    frame = frame[frame["delta"] != 0].reset_index(drop=True)

    singles = frame[frame["n_mut"] == 1]
    counts = {
        "rows_with_a_wild_type_reference": len(frame),
        "structures": int(frame["pdb"].nunique()),
        "improving": int((frame["delta"] > 0).sum()),
        "destroying": int((frame["delta"] < 0).sum()),
        "structures_with_an_improver": int(
            frame[frame["delta"] > 0]["pdb"].nunique()
        ),
        "singles": len(singles),
        "median_improvement": float(frame.loc[frame["delta"] > 0, "delta"].median()),
        "improvers_ge_0.5": int((frame["delta"] >= 0.5).sum()),
        "improvers_ge_1.0": int((frame["delta"] >= 1.0).sum()),
        "max_improvement": float(frame["delta"].max()),
    }

    matched = magnitude_matched(frame, config.seed)
    tests = []
    for label, part in (("all", frame), ("singles", singles), ("magnitude_matched", matched)):
        up = part.loc[part["delta"] > 0, "llr_sum"]
        down = part.loc[part["delta"] < 0, "llr_sum"]
        if len(up) < 5 or len(down) < 5:
            continue
        tests.append({
            "subset": label, "n_improving": len(up), "n_destroying": len(down),
            "median_llr_improving": float(up.median()),
            "median_llr_destroying": float(down.median()),
            "mannwhitney_p": float(mannwhitneyu(up, down).pvalue),
            "spearman_llr_delta": metrics.spearman(part["delta"], part["llr_sum"]),
        })

    per_structure = []
    for pdb, part in frame.groupby("pdb"):
        up = part.loc[part["delta"] > 0, "llr_sum"]
        down = part.loc[part["delta"] < 0, "llr_sum"]
        if len(up) < 2 or len(down) < 2:
            continue
        per_structure.append({
            "pdb": pdb, "n_improving": len(up), "n_destroying": len(down),
            "median_llr_improving": float(up.median()),
            "median_llr_destroying": float(down.median()),
            "improver_llr_is_lower": bool(up.median() < down.median()),
        })
    per_structure = pd.DataFrame(per_structure)

    paired = {}
    if len(per_structure) >= 2:
        paired = metrics.paired_wilcoxon(
            per_structure["median_llr_improving"],
            per_structure["median_llr_destroying"],
        )

    stamp = {"settings_hash": config.settings_hash}
    artifacts.write_table(pd.DataFrame([counts]), paths.TABLES / "e4_counts.csv", stamp)
    artifacts.write_table(pd.DataFrame(tests), paths.TABLES / "e4_tail_tests.csv", stamp)
    artifacts.write_table(per_structure, paths.TABLES / "e4_per_structure.csv", stamp)
    artifacts.write_table(pd.DataFrame([paired]) if paired else pd.DataFrame(),
                          paths.TABLES / "e4_paired.csv", stamp)
    return {"counts": counts, "tests": pd.DataFrame(tests),
            "per_structure": per_structure, "paired": paired}
