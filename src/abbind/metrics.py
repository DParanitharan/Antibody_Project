"""Within-complex ranking metrics, averaged over groups. Never pooled.

The mean is unweighted: depths run 12 to 140, so weighting would let two
structures decide the headline.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

MIN_GROUP_FOR_SPEARMAN = 5


def _clean(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    keep = np.isfinite(y_true) & np.isfinite(y_pred)
    return y_true[keep], y_pred[keep]


def spearman(y_true, y_pred) -> float:
    """Tie-corrected (midrank) Spearman. ``nan`` when either side is constant.

    ``nan`` rather than zero keeps an unscoreable group out of the mean.
    """
    y_true, y_pred = _clean(y_true, y_pred)
    if len(y_true) < 3 or len(set(y_true.tolist())) < 2 or len(set(y_pred.tolist())) < 2:
        return float("nan")
    return float(stats.spearmanr(y_true, y_pred).statistic)


def kendall_tau_b(y_true, y_pred) -> float:
    """Kendall tau-b. The tie-aware alternative, reported where ties are heavy."""
    y_true, y_pred = _clean(y_true, y_pred)
    if len(y_true) < 3 or len(set(y_true.tolist())) < 2 or len(set(y_pred.tolist())) < 2:
        return float("nan")
    return float(stats.kendalltau(y_true, y_pred, variant="b").statistic)


def achievable_spearman(y_true) -> float:
    """Best Spearman a continuous predictor can reach against these labels.

    Ties barely move it (0.9992 at 140 rows in 50 blocks), so this is not where
    ties hurt. They hurt by removing order: read ``tie_fraction`` alongside.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_true = y_true[np.isfinite(y_true)]
    if len(y_true) < 3 or len(set(y_true.tolist())) < 2:
        return float("nan")
    perfect = np.empty(len(y_true), dtype=float)
    perfect[np.argsort(y_true, kind="stable")] = np.arange(len(y_true), dtype=float)
    return float(stats.spearmanr(y_true, perfect).statistic)


def tie_fraction(y_true) -> float:
    """Share of rows whose label value is shared with at least one other row."""
    values = pd.Series(np.asarray(y_true, dtype=float))
    counts = values.map(values.value_counts())
    return float((counts > 1).mean()) if len(values) else float("nan")


def precision_at_k(y_true, y_pred, k: int, min_group: int = 0) -> float:
    """Share of the predicted top ``k`` whose label reaches the true k-th best.

    Scored against the k-th largest label rather than against a chosen set of k
    rows: where labels tie at that boundary, "the true top k" is not one set,
    and picking one by row order makes the metric depend on how the frame was
    sorted. ``nan`` below ``min_group``, where top-k says nothing.
    """
    y_true, y_pred = _clean(y_true, y_pred)
    if k == 0 or len(y_true) < max(k, min_group):
        return float("nan")
    threshold = np.sort(y_true)[-k]
    predicted_top = np.argsort(-y_pred, kind="stable")[:k]
    return float((y_true[predicted_top] >= threshold).sum()) / k


def enrichment_at_k(y_true, y_pred, k: int, min_group: int = 0) -> float:
    """Precision at ``k`` over what random selection gives; 1.0 is chance.

    The product metric: triage is a top-of-list decision, and a model can rank
    the bulk well while failing the only part anyone looks at. Chance is the
    share of rows reaching the threshold, which exceeds ``k/n`` under ties.
    """
    y_true, y_pred = _clean(y_true, y_pred)
    if k == 0 or len(y_true) < max(k, min_group):
        return float("nan")
    threshold = np.sort(y_true)[-k]
    chance = float((y_true >= threshold).sum()) / len(y_true)
    return precision_at_k(y_true, y_pred, k, min_group) / chance


def predicted_ranks_of_true_top_k(y_true, y_pred, k: int) -> np.ndarray:
    """Where the genuinely best ``k`` items land in the predicted order, 0-based.

    Precision at small ``k`` floors at zero on a large group, hiding whether the
    top was missed by three places or by half the list. This reports that.

    "The true top k" is every row reaching the k-th largest label, so under ties
    the result is longer than ``k`` rather than an arbitrary k of them.
    """
    y_true, y_pred = _clean(y_true, y_pred)
    if len(y_true) < k or k == 0:
        return np.array([], dtype=int)
    order = np.argsort(-y_pred, kind="stable")
    rank = np.empty(len(y_pred), dtype=int)
    rank[order] = np.arange(len(y_pred))
    threshold = np.sort(y_true)[-k]
    return np.sort(rank[y_true >= threshold])


def per_group(y_true, y_pred, groups, k_values=(5, 10),
              min_group_for_topk: int = 0) -> pd.DataFrame:
    """Every within-complex metric, one row per group.

    ``min_group_for_topk`` is the pre-registered candidate-count floor for the
    product metric; a shallower group reports no top-k rather than one computed
    from too few candidates to mean anything.
    """
    frame = pd.DataFrame({
        "group": np.asarray(groups),
        "y_true": np.asarray(y_true, dtype=float),
        "y_pred": np.asarray(y_pred, dtype=float),
    })
    rows = []
    for name, part in frame.groupby("group", sort=True):
        record = {
            "group": name,
            "n": len(part),
            "spearman": spearman(part.y_true, part.y_pred),
            "kendall_tau_b": kendall_tau_b(part.y_true, part.y_pred),
            "achievable_spearman": achievable_spearman(part.y_true),
            "tie_fraction": tie_fraction(part.y_true),
        }
        for k in k_values:
            record[f"precision_at_{k}"] = precision_at_k(
                part.y_true, part.y_pred, k, min_group_for_topk)
            record[f"enrichment_at_{k}"] = enrichment_at_k(
                part.y_true, part.y_pred, k, min_group_for_topk)
        rows.append(record)
    return pd.DataFrame(rows)


def aggregate(group_table: pd.DataFrame, column: str = "spearman") -> float:
    """Unweighted mean over groups, skipping groups where the metric is undefined."""
    values = group_table[column].to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    return float(values.mean()) if len(values) else float("nan")


def bootstrap_ci(values, resamples: int = 2000, alpha: float = 0.05,
                 seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap CI for the unweighted mean over groups.

    The resampling unit is the group: resampling rows would treat 140 correlated
    measurements of one panel as 140 independent facts.
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(resamples, len(values)), replace=True).mean(axis=1)
    return (
        float(np.quantile(draws, alpha / 2)),
        float(np.quantile(draws, 1 - alpha / 2)),
    )


def paired_wilcoxon(left, right) -> dict:
    """Paired signed-rank test over groups, with its power stated.

    The smallest two-sided p is 0.0156 at n=7 and 0.031 at n=6, so 0.05 needs
    every group to move the same way. ``min_achievable_p`` is returned so a null
    reads as underpowered rather than as evidence of no effect.
    """
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    keep = np.isfinite(left) & np.isfinite(right)
    left, right = left[keep], right[keep]
    n = int((left != right).sum())
    out = {
        "n_pairs": len(left),
        "n_nonzero": n,
        "min_achievable_p": float(2 / 2 ** n) if n else float("nan"),
        "median_difference": float(np.median(left - right)) if len(left) else float("nan"),
    }
    if n < 1:
        out["statistic"], out["p_value"] = float("nan"), float("nan")
        return out
    result = stats.wilcoxon(left, right, zero_method="wilcox", alternative="two-sided")
    out["statistic"] = float(result.statistic)
    out["p_value"] = float(result.pvalue)
    return out


def benjamini_hochberg(p_values, q: float = 0.05) -> pd.DataFrame:
    """Benjamini-Hochberg adjusted p-values over a declared family of tests.

    The family is declared in ``config/preregistration.md`` before results
    exist: choosing it afterwards is itself a form of multiple testing.
    """
    values = np.asarray(p_values, dtype=float)
    n = len(values)
    # An undefined p-value (all paired differences exactly zero) is no evidence
    # of a difference, so it enters the family at p = 1 rather than leaving it
    # and shrinking n. It must not stay NaN: the monotonicity pass below runs it
    # through np.minimum.accumulate, which would spread it over every test (A-30).
    ranking = np.where(np.isfinite(values), values, 1.0)
    order = np.argsort(ranking, kind="stable")
    ranked = ranking[order]
    # Step-up, then made monotone from the largest rank down so a small p can
    # never be adjusted above a larger one.
    scaled = ranked * n / np.arange(1, n + 1)
    adjusted = np.clip(np.minimum.accumulate(scaled[::-1])[::-1], 0, 1)
    out = np.empty(n, dtype=float)
    out[order] = adjusted
    return pd.DataFrame({
        "p_value": values,
        "p_adjusted": out,
        "significant": out <= q,
    })
