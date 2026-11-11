"""Config and the curation manifest.

`RunConfig.load` reads **every** key in `config/default.yaml` and rejects
unsupported values, so a setting cannot sit in the file describing behaviour the
code does not have. Its `settings_hash` goes on every result table.

The manifest is a gate: a system absent from it, or with `admitted` other than
`yes`, never reaches modelling.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd
import yaml

from abbind import paths
from abbind.artifacts import settings_hash

# Named per experiment rather than read lazily, so a missing or misspelt run
# setting fails at load rather than halfway through a run.
RUN_SETTINGS = {
    "e1": ("subsample_per_system", "folds", "inner_folds", "n_candidates",
           "reductions"),
    "e2": ("inner_folds", "n_candidates"),
    "e3": ("source_subsample_per_system",),
    "e5": ("subsample_per_system", "folds"),
    "e6": ("inner_folds", "n_candidates"),
}

MANIFEST_COLUMNS = {
    "dataset", "system", "label_type", "assay", "polarity", "polarity_method",
    "polarity_rho", "depth_raw", "depth_dedup", "censored", "floor_value",
    "admitted", "reason",
}


def _require(value: Any, allowed, name: str):
    if value not in allowed:
        raise ValueError(f"config {name}={value!r} is not supported; expected one of {allowed}")
    return value


@dataclass(frozen=True)
class PLMSpec:
    """Identity of one language model. These five fields are the cache key."""

    model_id: str
    checkpoint: str
    layer: str
    pooling: str


@dataclass(frozen=True)
class RunConfig:
    seed: int
    astar_quarantine: tuple[str, ...]
    min_depth: int
    min_depth_topk: int
    censoring_share: float
    purge_floor: bool
    kmer: int
    group_threshold: float
    antibody: PLMSpec
    antigen: PLMSpec
    fr4_length: int
    batch_size: int
    neighbourhood: int
    include_chain_indicators: bool
    families: tuple[str, ...]
    runs: dict
    min_effect_size: float
    r3_threshold_quantile: float
    r3_min_train_rows: int
    r3_min_test_rows: int
    r3_min_spearman: float
    bh_q: float
    bootstrap_resamples: int
    topk: tuple[int, ...]
    transfer_k: tuple[int, ...]
    raw: dict = field(repr=False, default_factory=dict)

    @property
    def settings_hash(self) -> str:
        return settings_hash(self.raw)

    def run(self, experiment: str) -> dict:
        """Settings for one experiment, as committed rather than passed in."""
        return dict(self.runs[experiment])

    @classmethod
    def load(cls, path=None) -> RunConfig:
        path = path or paths.DEFAULT_CONFIG
        with open(path) as handle:
            raw = yaml.safe_load(handle)
        if not isinstance(raw, dict):
            raise ValueError(f"{path} did not parse to a mapping")

        astar, abbi = raw["astar"], raw["abbibench"]
        grouping, plm = raw["grouping"], raw["plm"]
        features, models_, evaluation = raw["features"], raw["models"], raw["evaluation"]

        _require(astar["duplicate_policy"], {"mean"}, "astar.duplicate_policy")
        _require(abbi["label_family"], {"neg_log_kd"}, "abbibench.label_family")
        _require(grouping["measure"], {"kmer_jaccard"}, "grouping.measure")
        _require(evaluation["aggregation"], {"unweighted_mean_over_groups"},
                 "evaluation.aggregation")
        _require(abbi["mutation_reference"], {"crystal_matured"}, "abbibench.mutation_reference")
        _require(models_["reference"], {"lambdamart"}, "models.reference")

        return cls(
            seed=int(raw["seed"]),
            astar_quarantine=tuple(astar["quarantine"]),
            min_depth=int(astar["min_depth"]),
            min_depth_topk=int(astar["min_depth_topk"]),
            censoring_share=float(astar["censoring_share"]),
            purge_floor=bool(abbi["purge_floor"]),
            kmer=int(grouping["k"]),
            group_threshold=float(grouping["threshold"]),
            antibody=PLMSpec(**{k: plm["antibody"][k]
                                for k in ("model_id", "checkpoint", "layer", "pooling")}),
            antigen=PLMSpec(**{k: plm["antigen"][k]
                               for k in ("model_id", "checkpoint", "layer", "pooling")}),
            fr4_length=int(plm["antibody"]["fr4_length"]),
            batch_size=int(plm["antibody"]["batch_size"]),
            neighbourhood=int(features["neighbourhood"]),
            include_chain_indicators=bool(features["include_chain_indicators"]),
            families=tuple(models_["families"]),
            runs={name: {key: raw["runs"][name][key] for key in keys}
                  for name, keys in RUN_SETTINGS.items()},
            min_effect_size=float(evaluation["min_effect_size"]),
            r3_threshold_quantile=float(evaluation["r3_threshold_quantile"]),
            r3_min_train_rows=int(evaluation["r3_min_train_rows"]),
            r3_min_test_rows=int(evaluation["r3_min_test_rows"]),
            r3_min_spearman=float(evaluation["r3_min_spearman"]),
            bh_q=float(evaluation["bh_q"]),
            bootstrap_resamples=int(evaluation["bootstrap_resamples"]),
            topk=tuple(int(k) for k in evaluation["topk"]),
            transfer_k=tuple(int(k) for k in evaluation["transfer_k"]),
            raw=raw,
        )


def load_config(path=None) -> RunConfig:
    return RunConfig.load(path)


@dataclass(frozen=True)
class Manifest:
    table: pd.DataFrame

    def admitted(self, dataset: str) -> list[str]:
        rows = self.table
        keep = (rows["dataset"] == dataset) & (rows["admitted"] == "yes")
        return rows.loc[keep, "system"].tolist()

    def row(self, dataset: str, system: str) -> pd.Series:
        rows = self.table
        hit = rows[(rows["dataset"] == dataset) & (rows["system"] == system)]
        if len(hit) != 1:
            raise KeyError(f"{dataset}/{system} appears {len(hit)} times in the manifest")
        return hit.iloc[0]

    def assert_admitted(self, dataset: str, systems) -> None:
        intruders = sorted(set(systems) - set(self.admitted(dataset)))
        if intruders:
            raise ValueError(f"{dataset}: not admitted by the gate: {intruders}")

    def assert_label_family(self, dataset: str, family: str) -> None:
        """Admitted systems must all carry the one label family being pooled."""
        rows = self.table
        keep = (rows["dataset"] == dataset) & (rows["admitted"] == "yes")
        found = set(rows.loc[keep, "label_type"].unique())
        if found - {family}:
            raise ValueError(
                f"{dataset}: admitted systems mix label families {sorted(found)}; "
                f"only {family!r} may be pooled"
            )


def load_manifest(path=None) -> Manifest:
    path = path or paths.CURATION_MANIFEST
    table = pd.read_csv(path, dtype={"system": "string", "dataset": "string"})
    missing = MANIFEST_COLUMNS - set(table.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    if table.duplicated(["dataset", "system"]).any():
        raise ValueError(f"{path} has duplicate (dataset, system) rows")
    bad = set(table["admitted"].unique()) - {"yes", "no"}
    if bad:
        raise ValueError(f"{path}: 'admitted' must be yes or no, found {sorted(bad)}")
    return Manifest(table)
