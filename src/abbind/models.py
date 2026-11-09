"""Model families, their in-fold complexity search, and the transfer estimator.

Three families run side by side at every rung and are never selected between on
A*STAR: which one wins is a sample-size question. Elastic net is the only family
where transfer is exact; random forest averages label noise rather than chasing
it; gradient boosting is histogram-based, to stay laptop-feasible. LambdaMART is
a top-k-only reference.

The feature set is frozen after tuning; complexity never is.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FAMILIES = ("elastic_net", "random_forest", "gradient_boosting")
REFERENCE = "lambdamart"


def _grid(family: str, n_rows: int) -> list[dict]:
    """Candidate complexities, scaled to the sample size available."""
    small = n_rows < 2000
    if family == "elastic_net":
        alphas = [0.3, 1.0, 3.0, 10.0] if small else [0.001, 0.01, 0.1, 1.0]
        return [
            {"alpha": a, "l1_ratio": r}
            for a in alphas for r in (0.0, 0.15, 0.5, 0.9)
        ]
    if family == "random_forest":
        return [
            {"n_estimators": 400, "min_samples_leaf": leaf, "max_features": mf,
             "max_depth": depth}
            for leaf in ((2, 4, 8) if small else (1, 5, 20))
            for mf in ("sqrt", 0.3)
            for depth in ((4, None) if small else (8, None))
        ]
    if family == "gradient_boosting":
        return [
            {"max_iter": n, "learning_rate": lr, "max_depth": d,
             "min_samples_leaf": leaf, "l2_regularization": l2}
            for n, lr in ((150, 0.05), (400, 0.03))
            for d in ((2, 3) if small else (3, 6))
            for leaf in ((5, 15) if small else (20, 50))
            for l2 in ((1.0,) if small else (0.0,))
        ]
    raise ValueError(f"unknown family {family!r}")


def make_estimator(family: str, params: dict, seed: int):
    """One estimator. Linear models are scaled; trees are scale-invariant."""
    if family == "elastic_net":
        return Pipeline([
            ("scale", StandardScaler()),
            ("model", ElasticNet(random_state=seed, max_iter=20000, **params)),
        ])
    if family == "random_forest":
        return RandomForestRegressor(random_state=seed, n_jobs=-1, oob_score=False, **params)
    if family == "gradient_boosting":
        return HistGradientBoostingRegressor(random_state=seed, **params)
    raise ValueError(f"unknown family {family!r}")


@dataclass
class TunedFit:
    """A fitted model plus the complexity that was selected inside the fold."""

    family: str
    params: dict
    estimator: object
    inner_scores: list = field(default_factory=list)

    def predict(self, X) -> np.ndarray:
        return np.asarray(self.estimator.predict(X), dtype=float)


def _inner_score(estimator, X, y, groups, folds: int, seed: int) -> float:
    """Mean within-group Spearman across inner folds, grouped to avoid leakage.

    Scored by the metric the project is judged on: a model selected on squared
    error can be worse at ordering, which is all the output is used for.
    """
    from sklearn.model_selection import GroupKFold

    from abbind.metrics import aggregate, per_group

    unique = np.unique(groups)
    n_splits = int(min(folds, len(unique)))
    if n_splits < 2:
        return float("nan")
    scores = []
    for train, test in GroupKFold(n_splits=n_splits).split(X, y, groups=groups):
        fitted = estimator.fit(X[train], y[train])
        predicted = fitted.predict(X[test])
        scores.append(aggregate(per_group(y[test], predicted, groups[test])))
    finite = [s for s in scores if np.isfinite(s)]
    return float(np.mean(finite)) if finite else float("nan")


def tune_and_fit(family: str, X, y, groups, seed: int, inner_folds: int = 5,
                 n_candidates: int = 20) -> TunedFit:
    """Select complexity inside the training rows only, then fit on all of them.

    The outer fold is never consulted: using its best settings would turn it
    into a validation set, the mistake nested CV exists to prevent.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    groups = np.asarray(groups)
    grid = _grid(family, len(y))
    if n_candidates and len(grid) > n_candidates:
        rng = np.random.default_rng(seed)
        grid = [grid[i] for i in rng.choice(len(grid), size=n_candidates, replace=False)]

    scored = []
    for params in grid:
        score = _inner_score(make_estimator(family, params, seed), X, y, groups,
                             inner_folds, seed)
        scored.append((score, params))
    finite = [(s, p) for s, p in scored if np.isfinite(s)]
    best = max(finite, key=lambda item: item[0])[1] if finite else grid[0]
    estimator = make_estimator(family, best, seed).fit(X, y)
    return TunedFit(family, best, estimator, [s for s, _ in scored])


def fit_lambdamart(X, y, groups, seed: int, n_estimators: int = 300):
    """LambdaMART via LightGBM ``lambdarank``, scored on top-k only.

    Relevance grades are binned within each group: grading globally would teach
    the between-complex ordering the metric ignores.
    """
    import lightgbm as lgb

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    groups = np.asarray(groups)

    order = np.argsort(groups, kind="stable")
    X, y, groups = X[order], y[order], groups[order]
    _, counts = np.unique(groups, return_counts=True)

    grades = np.zeros(len(y), dtype=int)
    for name in np.unique(groups):
        mask = groups == name
        values = y[mask]
        if len(set(values.tolist())) < 2:
            continue
        quantiles = np.quantile(values, [0.25, 0.5, 0.75])
        grades[mask] = np.searchsorted(quantiles, values, side="left")

    # n_jobs=1 is not a performance choice: LightGBM ships its own libomp and
    # scikit-learn loads another, and with both in one process LightGBM
    # deadlocks in an OpenMP join barrier inside LGBM_DatasetCreateFromMats.
    model = lgb.LGBMRanker(
        objective="lambdarank", n_estimators=n_estimators, learning_rate=0.05,
        num_leaves=15, min_child_samples=5, random_state=seed, verbose=-1,
        n_jobs=1,
    )
    model.fit(X, grades, group=counts)
    return model, order


@dataclass
class TransferFit:
    """A linear model pulled toward a source model's coefficients."""

    coef: np.ndarray
    intercept: float
    lam: float
    scaler: StandardScaler

    def predict(self, X) -> np.ndarray:
        return self.scaler.transform(np.asarray(X, dtype=float)) @ self.coef + self.intercept


def fit_source(X, y, seed: int, alpha: float = 1.0) -> tuple[np.ndarray, float, StandardScaler]:
    """Fit the source model whose coefficients the target is pulled toward."""
    X = np.asarray(X, dtype=float)
    scaler = StandardScaler().fit(X)
    model = ElasticNet(alpha=alpha, l1_ratio=0.0, random_state=seed, max_iter=20000)
    model.fit(scaler.transform(X), np.asarray(y, dtype=float))
    return model.coef_.copy(), float(model.intercept_), scaler


def fit_transfer(X, y, source_coef: np.ndarray, source_intercept: float,
                 scaler: StandardScaler, lam: float) -> TransferFit:
    """Minimise ``||y - Xb||^2 + lam * ||b - b_src||^2``.

    Substituting ``c = b - b_src`` makes this ridge on the residual, so
    ``lam -> inf`` is R6 and ``lam = 0`` is the from-scratch control. Both limits
    come from one estimator, so the control cannot drift from the treatment.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    Z = scaler.transform(X)
    residual = y - (Z @ source_coef + source_intercept)
    if lam == float("inf"):
        return TransferFit(source_coef.copy(), source_intercept, lam, scaler)
    ridge = ElasticNet(alpha=max(lam, 1e-9), l1_ratio=0.0, random_state=0, max_iter=20000)
    ridge.fit(Z, residual)
    return TransferFit(
        source_coef + ridge.coef_,
        source_intercept + float(ridge.intercept_),
        lam,
        scaler,
    )


def within_group_normaliser(y, groups):
    """Per-group mean and sd, fitted on training rows only."""
    y = np.asarray(y, dtype=float)
    groups = np.asarray(groups)
    stats = {}
    for name in np.unique(groups):
        values = y[groups == name]
        sd = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        stats[name] = (float(values.mean()), sd if sd > 1e-12 else 1.0)
    return stats


def apply_normaliser(y, groups, stats, fallback=(0.0, 1.0)):
    """Standardise within group. An unseen group gets the identity shift.

    At R5 the held-out complex has no training rows and so no scale; identity
    makes that explicit instead of imputing a global mean.
    """
    y = np.asarray(y, dtype=float)
    groups = np.asarray(groups)
    out = np.empty_like(y)
    for index, (value, name) in enumerate(zip(y, groups, strict=True)):
        mean, sd = stats.get(name, fallback)
        out[index] = (value - mean) / sd
    return out
