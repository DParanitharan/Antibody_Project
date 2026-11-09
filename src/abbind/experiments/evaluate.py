"""The shared evaluation loop. Every rung and arm goes through this one path.

The normaliser, complexity search and constant-column drop all use training rows
only. The test target is never normalised: Spearman within a group is invariant
to it, and an unseen complex supplies no scale.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from abbind import metrics, models, splits
from abbind.features import assemble


def _prepare(X: pd.DataFrame, train_groups, train_index):
    """-> (matrix, dropped, n_filled). Drop and fill are fitted on train rows."""
    kept, dropped = assemble.drop_constant(X.iloc[train_index], train_groups)
    subset = X.loc[:, kept.columns]
    _, statistics, report = assemble.impute(subset.iloc[train_index])
    filled, _, _ = assemble.impute(subset, statistics)
    return filled, dropped, int(report["n_missing"].sum()) if len(report) else 0


def evaluate_folds(X: pd.DataFrame, y, groups, folds, families, seed: int,
                   inner_folds: int = 5, n_candidates: int = 20,
                   k_values=(5, 10)) -> pd.DataFrame:
    """Fit and score every family over a list of ``(train, test, name)`` folds.

    One row per (family, fold), carrying the complexity selected inside that
    fold so a reader can see whether the search was stable or wandering.
    """
    y = np.asarray(y, dtype=float)
    groups = np.asarray(groups)
    records = []
    for train, test, name in folds:
        splits.assert_disjoint(train, test)
        if len(train) < 20 or len(test) < 3:
            continue
        clean, dropped, n_filled = _prepare(X, groups[train], train)
        matrix = clean.to_numpy(dtype=float)
        stats = models.within_group_normaliser(y[train], groups[train])
        y_train = models.apply_normaliser(y[train], groups[train], stats)

        for family in families:
            fit = models.tune_and_fit(
                family, matrix[train], y_train, groups[train], seed,
                inner_folds=inner_folds, n_candidates=n_candidates,
            )
            predicted = fit.predict(matrix[test])
            table = metrics.per_group(y[test], predicted, groups[test], k_values)
            for _, row in table.iterrows():
                records.append({
                    "family": family, "fold": str(name), "params": str(fit.params),
                    "n_train": len(train), "n_features": matrix.shape[1],
                    "n_dropped_constant": len(dropped), "n_imputed": n_filled,
                    **row.to_dict(),
                })
    return pd.DataFrame(records)


def evaluate_baselines(X: pd.DataFrame, y, groups, baselines: dict[str, str],
                       k_values=(5, 10)) -> pd.DataFrame:
    """Score single-column baselines, with no fitting at all.

    An untrained baseline is the honest bar: a model that cannot beat raw
    likelihood or a substitution matrix has learned nothing those give free.
    ``sign`` negates a column pointing the wrong way, as a lower BLOSUM score
    means a more disruptive substitution.
    """
    y = np.asarray(y, dtype=float)
    groups = np.asarray(groups)
    records = []
    for name, spec in baselines.items():
        column, _, sign = spec.partition(":")
        if column not in X.columns:
            continue
        raw = X[column].to_numpy(dtype=float)
        if not np.isfinite(raw).all():
            continue
        predicted = raw * (-1.0 if sign == "neg" else 1.0)
        table = metrics.per_group(y, predicted, groups, k_values)
        for _, row in table.iterrows():
            records.append({"baseline": name, **row.to_dict()})
    return pd.DataFrame(records)


def label_shuffle_control(X: pd.DataFrame, y, groups, folds, family: str, seed: int,
                          n_repeats: int = 3, inner_folds: int = 3,
                          n_candidates: int = 6) -> pd.DataFrame:
    """Shuffle labels within each group and re-run. Must collapse to chance.

    Within, not globally: a global shuffle also destroys between-complex
    structure, so the model could still score by predicting complex means and
    the control would pass for the wrong reason.
    """
    y = np.asarray(y, dtype=float)
    groups = np.asarray(groups)
    folds = list(folds)
    records = []
    for repeat in range(n_repeats):
        rng = np.random.default_rng(seed + repeat)
        shuffled = y.copy()
        for name in np.unique(groups):
            mask = groups == name
            shuffled[mask] = rng.permutation(y[mask])
        table = evaluate_folds(
            X, shuffled, groups, folds, [family], seed + repeat,
            inner_folds=inner_folds, n_candidates=n_candidates,
        )
        if len(table):
            records.append({
                "repeat": repeat,
                "mean_spearman": metrics.aggregate(table),
            })
    return pd.DataFrame(records)


def summarise(table: pd.DataFrame, by=("family",), column: str = "spearman",
              resamples: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Aggregate per-fold metrics to the reported number, with a bootstrap CI.

    Unweighted mean over groups, bootstrap over groups, both pre-registered.
    ``n_groups`` is carried because at 6 or 7 it governs reading everything else.
    """
    if table.empty:
        return pd.DataFrame()
    rows = []
    for key, part in table.groupby(list(by), sort=True):
        values = part[column].to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        low, high = metrics.bootstrap_ci(finite, resamples=resamples, seed=seed)
        record = dict(zip(by, key if isinstance(key, tuple) else (key,), strict=True))
        record.update({
            "n_groups": len(finite),
            f"mean_{column}": float(finite.mean()) if len(finite) else float("nan"),
            f"median_{column}": float(np.median(finite)) if len(finite) else float("nan"),
            f"sd_{column}": float(finite.std(ddof=1)) if len(finite) > 1 else float("nan"),
            "ci_low": low, "ci_high": high,
            "mean_achievable_spearman": float(
                part["achievable_spearman"].mean()
            ) if "achievable_spearman" in part else float("nan"),
        })
        rows.append(record)
    return pd.DataFrame(rows)


def compare_arms(per_fold: dict[str, pd.DataFrame], reference: str,
                 column: str = "spearman") -> pd.DataFrame:
    """Paired comparison of each arm against a reference, over shared folds.

    Paired over the same held-out complexes: between-complex spread is several
    times the between-arm difference, which would swamp an unpaired test at n=7.
    """
    if reference not in per_fold:
        raise KeyError(f"reference arm {reference!r} not among {sorted(per_fold)}")
    base = per_fold[reference].set_index(["family", "fold"])[column]
    rows = []
    for arm, table in per_fold.items():
        if arm == reference:
            continue
        other = table.set_index(["family", "fold"])[column]
        shared = base.index.intersection(other.index)
        if not len(shared):
            continue
        test = metrics.paired_wilcoxon(other.loc[shared], base.loc[shared])
        rows.append({
            "arm": arm, "reference": reference, "n_pairs": len(shared),
            "mean_difference": float(
                (other.loc[shared] - base.loc[shared]).mean()
            ), **test,
        })
    return pd.DataFrame(rows)


def evaluate_reference_folds(X: pd.DataFrame, y, groups, folds, seed: int,
                             k_values=(5, 10), n_estimators: int = 300) -> pd.DataFrame:
    """LambdaMART over the same folds, a reference rather than a fourth family.

    It optimises ranking directly, so the pre-registration reads top-k from it,
    not Spearman. No normaliser: relevance grades are already binned per group.
    """
    y = np.asarray(y, dtype=float)
    groups = np.asarray(groups)
    records = []
    for train, test, name in folds:
        splits.assert_disjoint(train, test)
        if len(train) < 20 or len(test) < 3:
            continue
        clean, dropped, n_filled = _prepare(X, groups[train], train)
        matrix = clean.to_numpy(dtype=float)
        model, _ = models.fit_lambdamart(
            matrix[train], y[train], groups[train], seed, n_estimators=n_estimators
        )
        predicted = np.asarray(model.predict(matrix[test]), dtype=float)
        for _, row in metrics.per_group(y[test], predicted, groups[test],
                                        k_values).iterrows():
            records.append({
                "family": models.REFERENCE, "fold": str(name),
                "n_train": len(train), "n_features": matrix.shape[1],
                "n_dropped_constant": len(dropped), "n_imputed": n_filled,
                **row.to_dict(),
            })
    return pd.DataFrame(records)
