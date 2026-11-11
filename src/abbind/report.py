"""Turns per-fold tables into the reported numbers.

Nothing here computes a new metric; it applies the thresholds fixed in
``config/preregistration.md``: the 0.10 minimum gain, the declared
Benjamini-Hochberg family, and the 0.03-0.10 "within noise" band.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from abbind import artifacts, metrics, paths

# Darren's measured A*STAR antibody-side baseline, the only prior that exists
# for this data. R5a is reported against it.
MEASURED_PRIOR = 0.285


def verdict(gain: float, minimum: float, noise: float = 0.03) -> str:
    """Pre-registered reading of an observed gain."""
    if not np.isfinite(gain):
        return "undefined"
    if abs(gain) < noise:
        return "hyperparameter noise"
    if abs(gain) < minimum:
        return "within noise"
    return "a result" if gain > 0 else "a result against"


def _for_rung(frame: pd.DataFrame, rung: str) -> pd.DataFrame:
    """Rows for one rung. A single-rung experiment has no rung column to filter on."""
    if "rung" not in frame.columns:
        return frame
    return frame[frame["rung"] == rung]


def compare_to_baselines(summary: pd.DataFrame, baselines: pd.DataFrame, rung: str,
                         minimum: float,
                         prior: float | None = MEASURED_PRIOR) -> pd.DataFrame:
    """Each arm against the best rank-scoreable baseline on the same rung.

    ``prior`` is an A*STAR antibody-side number, so every other dataset passes
    None rather than invite a cross-dataset comparison it does not support.
    """
    base = _for_rung(baselines, rung)
    if base.empty:
        return pd.DataFrame()
    best = base.loc[base["mean_spearman"].idxmax()]
    rows = []
    for _, row in _for_rung(summary, rung).iterrows():
        gain = row["mean_spearman"] - best["mean_spearman"]
        entry = {
            "rung": rung, "arm": row["arm"], "family": row["family"],
            "mean_spearman": row["mean_spearman"],
            "n_groups": row.get("n_groups"),
            "n_groups_undefined": row.get("n_groups_undefined"),
            "ci_low": row["ci_low"], "ci_high": row["ci_high"],
            "best_baseline": best["baseline"],
            "baseline_spearman": best["mean_spearman"],
            "gain": gain, "verdict": verdict(gain, minimum),
        }
        if prior is not None:
            entry["vs_measured_prior"] = row["mean_spearman"] - prior
        rows.append(entry)
    return pd.DataFrame(rows).sort_values("gain", ascending=False)


def paired_family(per_fold: pd.DataFrame, rung: str, reference_arm: str,
                  q: float, unit: str = "fold") -> pd.DataFrame:
    """Every arm against a reference, paired over folds, then BH-adjusted.

    The family is declared in advance, so the correction covers all of it and
    not just whichever comparisons looked favourable.

    ``unit="group"`` averages folds within each group first -- A-21's bootstrap
    unit -- and is reported only as the A-31 sensitivity analysis, never as the
    primary test.
    """
    if unit not in ("fold", "group"):
        raise ValueError(f"unit must be 'fold' or 'group', not {unit!r}")
    part = _for_rung(per_fold, rung)
    if unit == "group":
        part = part.groupby(["arm", "family", "group"],
                            as_index=False)["spearman"].mean()
        key = ["family", "group"]
    else:
        # Keyed on the group too: a k-fold rung holds every group in every fold,
        # so (family, fold) is not unique and pairing would rest on row order.
        key = ["family", "fold", "group"]
    reference = part[part["arm"] == reference_arm].set_index(key)["spearman"]
    if reference.empty:
        return pd.DataFrame()
    rows = []
    for (arm, family), group in part.groupby(["arm", "family"]):
        if arm == reference_arm:
            continue
        other = group.set_index(key)["spearman"]
        shared = reference.index.intersection(other.index)
        if len(shared) < 3:
            continue
        test = metrics.paired_wilcoxon(other.loc[shared], reference.loc[shared])
        rows.append({
            "rung": rung, "arm": arm, "family": family, "reference": reference_arm,
            "n_pairs": len(shared),
            "mean_difference": float((other.loc[shared] - reference.loc[shared]).mean()),
            **test,
        })
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    adjusted = metrics.benjamini_hochberg(table["p_value"], q)
    table["p_adjusted"] = adjusted["p_adjusted"].to_numpy()
    table["significant_after_bh"] = adjusted["significant"].to_numpy()
    return table.sort_values("p_value")


def headline(summary: pd.DataFrame, baselines: pd.DataFrame, minimum: float,
             rungs: tuple[str, ...] = ("R5a", "R5b")) -> dict:
    """The one paragraph of numbers the dossier leads with."""
    out = {}
    for rung in rungs:
        part = _for_rung(summary, rung)
        if part.empty:
            continue
        # Only cells scored on every group the rung offers. A model that
        # collapsed to a constant on four folds of six is averaged over the two
        # it survived, which flatters it and tightens its interval; such a cell
        # must not be able to win the headline.
        if "n_groups" in part.columns and part["n_groups"].notna().any():
            part = part[part["n_groups"] == part["n_groups"].max()]
        best = part.loc[part["mean_spearman"].idxmax()]
        base = _for_rung(baselines, rung)
        best_base = base.loc[base["mean_spearman"].idxmax()] if not base.empty else None
        out[rung] = {
            "n_groups": int(best["n_groups"]),
            "best_arm": best["arm"], "best_family": best["family"],
            "mean_spearman": float(best["mean_spearman"]),
            "ci": (float(best["ci_low"]), float(best["ci_high"])),
            "sd_over_groups": float(best["sd_spearman"]),
            "best_baseline": None if best_base is None else best_base["baseline"],
            "baseline_spearman": None if best_base is None
            else float(best_base["mean_spearman"]),
            "gain_over_baseline": None if best_base is None
            else float(best["mean_spearman"] - best_base["mean_spearman"]),
            "n_groups_undefined": int(best.get("n_groups_undefined", 0) or 0),
            "verdict": "undefined" if best_base is None
            else verdict(best["mean_spearman"] - best_base["mean_spearman"], minimum),
            "ci_excludes_zero": bool(best["ci_low"] > 0),
        }
    return out


def bh_across_family(tables: dict, q: float) -> pd.DataFrame:
    """One Benjamini-Hochberg correction pooled over every paired test that ran.

    The pre-registration declares 3 families x 5 arms x 4 rungs = 60 tests but
    enumerates neither the arms nor the rungs, and the realised grid is twelve
    arms wide, so the declared family cannot be reconstructed. Pooling every
    test run is the conservative reading: nothing leaves the family after its
    p-value was seen. The per-rung tables are the weaker correction.
    """
    parts = [table.assign(experiment=name) for name, table in tables.items()
             if not table.empty]
    if not parts:
        return pd.DataFrame()
    pooled = pd.concat(parts, ignore_index=True)
    adjusted = metrics.benjamini_hochberg(pooled["p_value"], q)
    pooled["p_adjusted_family"] = adjusted["p_adjusted"].to_numpy()
    pooled["significant_in_family"] = adjusted["significant"].to_numpy()
    pooled["family_size"] = len(pooled)
    columns = ["experiment", "rung", "arm", "family", "reference", "n_pairs",
               "mean_difference", "p_value", "p_adjusted_family",
               "significant_in_family", "family_size"]
    return pooled[columns].sort_values("p_value").reset_index(drop=True)


def write_all(config, summary: pd.DataFrame, baselines: pd.DataFrame,
              per_fold: pd.DataFrame, rungs: tuple[str, ...] = ("R5a", "R5b"),
              name: str = "", prior: float | None = MEASURED_PRIOR) -> dict:
    """Write the report tables for one experiment.

    ``name`` namespaces the filenames so a second experiment cannot overwrite
    the first's headline.
    """
    stamp = artifacts.run_stamp(config.settings_hash)
    prefix = f"report_{name}_" if name else "report_"
    outputs = {}
    for rung in rungs:
        comparison = compare_to_baselines(summary, baselines, rung,
                                          config.min_effect_size, prior=prior)
        if rung == "R3" and not comparison.empty:
            # The pre-registered extrapolation threshold, applied rather than
            # left in prose.
            comparison["meets_r3_threshold"] = (
                comparison["mean_spearman"] >= config.r3_min_spearman
            )
        if not comparison.empty:
            artifacts.write_table(comparison,
                                  paths.TABLES / f"{prefix}{rung}_vs_baseline.csv", stamp)
            outputs[f"{rung}_vs_baseline"] = comparison
        family = paired_family(per_fold, rung, "tabular", config.bh_q)
        if not family.empty:
            artifacts.write_table(family, paths.TABLES / f"{prefix}{rung}_paired_bh.csv",
                                  stamp)
            outputs[f"{rung}_paired_bh"] = family
    summary_out = headline(summary, baselines, config.min_effect_size, rungs=rungs)
    artifacts.write_json(summary_out, paths.TABLES / f"{prefix}headline.json")
    outputs["headline"] = summary_out
    return outputs
