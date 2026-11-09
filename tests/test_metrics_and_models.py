"""Metric invariants, model determinism, and the miniature end-to-end run."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from abbind import metrics, models, report, splits
from abbind.experiments import evaluate
from abbind.features import assemble


class TestRankMetrics:
    def test_constant_prediction_is_undefined_not_zero(self):
        # A rank metric cannot score a constant: no variance means no ranks.
        assert np.isnan(metrics.spearman([1.0, 2, 3, 4], [5.0, 5, 5, 5]))
        assert np.isnan(metrics.spearman([5.0, 5, 5, 5], [1.0, 2, 3, 4]))

    def test_perfect_and_reversed(self):
        y = np.arange(10.0)
        assert metrics.spearman(y, y) == pytest.approx(1.0)
        assert metrics.spearman(y, -y) == pytest.approx(-1.0)

    def test_spearman_is_invariant_to_monotone_transform_of_the_target(self):
        y = np.array([1.0, 2, 3, 4, 5])
        p = np.array([2.0, 1, 4, 3, 5])
        assert metrics.spearman(y, p) == pytest.approx(metrics.spearman(y * 3 - 7, p))

    def test_achievable_spearman_is_below_one_when_labels_tie(self):
        tied = np.array([1.0, 1, 1, 2, 2, 3])
        assert metrics.achievable_spearman(tied) < 1.0
        assert metrics.achievable_spearman(np.arange(6.0)) == pytest.approx(1.0)

    def test_tie_fraction(self):
        assert metrics.tie_fraction([1.0, 1, 2, 3]) == pytest.approx(0.5)
        assert metrics.tie_fraction([1.0, 2, 3, 4]) == pytest.approx(0.0)

    def test_enrichment_chance_is_one(self):
        y = np.arange(40.0)
        rng = np.random.default_rng(0)
        draws = [metrics.enrichment_at_k(y, rng.permutation(y), 10) for _ in range(3000)]
        assert np.mean(draws) == pytest.approx(1.0, abs=0.06)

    def test_enrichment_bounds(self):
        y = np.arange(20.0)
        assert metrics.enrichment_at_k(y, y, 5) == pytest.approx(4.0)
        assert metrics.enrichment_at_k(y, -y, 5) == pytest.approx(0.0)


class TestAggregation:
    def test_unweighted_mean_ignores_group_size(self):
        table = pd.DataFrame({"spearman": [0.0, 1.0], "n": [1000, 3]})
        assert metrics.aggregate(table) == pytest.approx(0.5)

    def test_undefined_groups_are_skipped_not_counted_as_zero(self):
        table = pd.DataFrame({"spearman": [0.8, np.nan]})
        assert metrics.aggregate(table) == pytest.approx(0.8)

    def test_bootstrap_resamples_groups_and_brackets_the_mean(self):
        values = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
        low, high = metrics.bootstrap_ci(values, resamples=2000, seed=0)
        assert low < np.mean(values) < high


class TestPairedTestAndMultiplicity:
    def test_min_achievable_p_at_seven_pairs(self):
        out = metrics.paired_wilcoxon([2.0] * 7, [1.0] * 7)
        assert out["min_achievable_p"] == pytest.approx(0.015625)
        assert out["p_value"] == pytest.approx(0.015625)

    def test_min_achievable_p_at_six_pairs(self):
        out = metrics.paired_wilcoxon([2.0] * 6, [1.0] * 6)
        assert out["min_achievable_p"] == pytest.approx(0.03125)

    def test_benjamini_hochberg_is_monotone_and_bounded(self):
        p = [0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216]
        out = metrics.benjamini_hochberg(p, 0.05)
        ordered = out["p_adjusted"].to_numpy()[np.argsort(p)]
        assert (np.diff(ordered) >= -1e-12).all()
        assert ((out["p_adjusted"] >= 0) & (out["p_adjusted"] <= 1)).all()
        assert out["p_adjusted"].to_numpy()[0] == pytest.approx(0.01)

    def test_benjamini_hochberg_never_lowers_a_p_value(self):
        p = [0.01, 0.5, 0.9]
        out = metrics.benjamini_hochberg(p)
        assert (out["p_adjusted"].to_numpy() >= np.array(p) - 1e-12).all()


class TestNormaliser:
    def test_fitted_on_train_groups_only(self):
        y = np.array([1.0, 2, 3, 10, 20, 30])
        groups = np.array(["a", "a", "a", "b", "b", "b"])
        stats = models.within_group_normaliser(y[:3], groups[:3])
        assert set(stats) == {"a"}

    def test_unseen_group_gets_identity_not_the_global_mean(self):
        stats = models.within_group_normaliser(np.array([1.0, 2, 3]), np.array(["a"] * 3))
        out = models.apply_normaliser(np.array([100.0]), np.array(["z"]), stats)
        assert out[0] == pytest.approx(100.0)


class TestTransferLimits:
    """lam -> inf recovers the source model; lam = 0 is the from-scratch control."""

    def _data(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(200, 5))
        y = X @ np.array([2.0, -1, 0.5, 0, 0]) + rng.normal(scale=0.1, size=200)
        return X, y

    def test_infinite_lambda_keeps_the_source_coefficients(self):
        X, y = self._data()
        coef, intercept, scaler = models.fit_source(X, y, seed=0)
        fit = models.fit_transfer(X, y, coef, intercept, scaler, float("inf"))
        assert np.allclose(fit.coef, coef)

    def test_zero_lambda_moves_away_from_the_source(self):
        X, y = self._data()
        coef, intercept, scaler = models.fit_source(X, y, seed=0, alpha=50.0)
        fit = models.fit_transfer(X, y, coef, intercept, scaler, 0.0)
        assert not np.allclose(fit.coef, coef)
        # The unpenalised fit must track the target better than the shrunk source.
        source_error = np.mean((scaler.transform(X) @ coef + intercept - y) ** 2)
        assert np.mean((fit.predict(X) - y) ** 2) < source_error


class TestSplits:
    def test_leave_one_group_out_covers_every_group_exactly_once(self):
        groups = np.array(["a", "a", "b", "c", "c", "c"])
        folds = list(splits.leave_one_group_out(groups))
        assert len(folds) == 3
        for train, test, name in folds:
            splits.assert_disjoint(train, test)
            assert set(groups[test]) == {name}
            assert name not in set(groups[train])

    def test_transfer_split_never_scores_an_adaptation_row(self):
        groups = np.array(["a"] * 20 + ["b"] * 20)
        for adapt, test, _ in splits.transfer_split(groups, k=5, seed=0):
            assert len(adapt) == 5
            assert not set(adapt) & set(test)

    def test_transfer_at_k_zero_adapts_nothing(self):
        groups = np.array(["a"] * 10)
        adapt, test, _ = next(iter(splits.transfer_split(groups, k=0, seed=0)))
        assert len(adapt) == 0 and len(test) == 10

    def test_disjointness_assertion_can_fail(self):
        with pytest.raises(AssertionError):
            splits.assert_disjoint(np.array([0, 1, 2]), np.array([2, 3]))

    def test_unseen_order_split_is_strictly_above_threshold(self):
        train, test = splits.unseen_order_split([1, 1, 2, 3, 4], threshold=2)
        assert sorted(train.tolist()) == [0, 1, 2]
        assert sorted(test.tolist()) == [3, 4]


def _toy(n_groups=4, per_group=40, seed=0):
    rng = np.random.default_rng(seed)
    rows, ys, groups = [], [], []
    for g in range(n_groups):
        X = rng.normal(size=(per_group, 4))
        offset = g * 10.0
        y = (X @ np.array([1.5, -0.8, 0.0, 0.0]) + offset
             + rng.normal(scale=0.05, size=per_group))
        rows.append(X)
        ys.append(y)
        groups += [f"g{g}"] * per_group
    X = pd.DataFrame(np.vstack(rows), columns=[f"f{i}" for i in range(4)])
    return X, np.concatenate(ys), np.array(groups)


@pytest.mark.smoke
class TestEndToEndSmoke:
    def test_pipeline_recovers_a_signal_it_should_find(self):
        X, y, groups = _toy()
        folds = list(splits.leave_one_group_out(groups))
        table = evaluate.evaluate_folds(X, y, groups, folds, ["elastic_net"], seed=0,
                                        inner_folds=2, n_candidates=4)
        assert len(table) == 4
        assert metrics.aggregate(table) > 0.8

    def test_label_shuffle_collapses_to_chance(self):
        X, y, groups = _toy()
        folds = list(splits.leave_one_group_out(groups))
        control = evaluate.label_shuffle_control(
            X, y, groups, folds, "elastic_net", seed=0,
            n_repeats=2, inner_folds=2, n_candidates=2,
        )
        assert abs(control["mean_spearman"].mean()) < 0.35

    def test_results_are_deterministic_under_a_fixed_seed(self):
        X, y, groups = _toy()
        folds = list(splits.leave_one_group_out(groups))
        first = evaluate.evaluate_folds(X, y, groups, folds, ["random_forest"], seed=7,
                                        inner_folds=2, n_candidates=3)
        second = evaluate.evaluate_folds(X, y, groups, folds, ["random_forest"], seed=7,
                                         inner_folds=2, n_candidates=3)
        pd.testing.assert_frame_equal(first, second)

    def test_offsets_between_groups_do_not_help_a_within_group_metric(self):
        # Group identity is a huge between-group signal and must not lift the
        # within-group score, which is the whole point of the metric.
        X, _, groups = _toy()
        X = X.copy()
        X["group_offset"] = [float(g[1:]) * 10 for g in groups]
        _, dropped = assemble.drop_constant(X, groups)
        assert "group_offset" in dropped


def test_lambdamart_runs_with_sklearn_already_imported():
    """Regression guard for the duplicate-libomp deadlock.

    LightGBM bundles its own libomp and scikit-learn loads another. With both
    live in one process, a multi-threaded LGBMRanker hangs forever in an
    OpenMP join barrier inside LGBM_DatasetCreateFromMats. Importing sklearn
    first reproduces the arrangement that hung; this must return.
    """
    from sklearn.ensemble import RandomForestRegressor

    from abbind.models import fit_lambdamart

    rng = np.random.default_rng(0)
    X = rng.standard_normal((120, 8))
    y = X[:, 0] + rng.standard_normal(120) * 0.2
    groups = np.repeat(np.arange(4), 30)
    RandomForestRegressor(n_estimators=5).fit(X, y)

    model, order = fit_lambdamart(X, y, groups, seed=0, n_estimators=20)
    assert model.get_params()["n_jobs"] == 1
    assert len(order) == len(y)
    assert np.isfinite(model.predict(X[:5])).all()


def _summary_frame(with_rung: bool):
    rows = [{"arm": "tabular", "family": "random_forest", "mean_spearman": 0.40,
             "ci_low": 0.2, "ci_high": 0.6, "n_groups": 7, "sd_spearman": 0.1},
            {"arm": "llr_only", "family": "random_forest", "mean_spearman": 0.10,
             "ci_low": -0.1, "ci_high": 0.3, "n_groups": 7, "sd_spearman": 0.1}]
    frame = pd.DataFrame(rows)
    if with_rung:
        frame.insert(0, "rung", "R5a")
    return frame


def _baseline_frame(with_rung: bool):
    frame = pd.DataFrame([{"baseline": "mutation_count", "mean_spearman": 0.05},
                          {"baseline": "blosum62", "mean_spearman": -0.20}])
    if with_rung:
        frame.insert(0, "rung", "R5a")
    return frame


def test_compare_to_baselines_accepts_a_baseline_table_without_a_rung_column():
    """E1 and E6 score baselines once, not per rung, so the column is absent.

    The rung-filtering form raised KeyError on those tables, which would have
    produced no report rows for either experiment.
    """
    out = report.compare_to_baselines(_summary_frame(True), _baseline_frame(False),
                                      "R5a", 0.10)
    assert len(out) == 2
    assert set(out["best_baseline"]) == {"mutation_count"}


def test_compare_to_baselines_handles_a_single_rung_summary():
    """E6 has one rung and therefore no rung column on either table."""
    out = report.compare_to_baselines(_summary_frame(False), _baseline_frame(False),
                                      "antigen", 0.10)
    assert len(out) == 2
    assert set(out["rung"]) == {"antigen"}


def test_measured_prior_column_appears_only_when_a_prior_is_given():
    """The prior is A*STAR antibody-side; other datasets must not carry it."""
    summary, baselines = _summary_frame(True), _baseline_frame(True)
    with_prior = report.compare_to_baselines(summary, baselines, "R5a", 0.10)
    without = report.compare_to_baselines(summary, baselines, "R5a", 0.10, prior=None)

    assert "vs_measured_prior" in with_prior.columns
    assert "vs_measured_prior" not in without.columns
    assert with_prior["vs_measured_prior"].iloc[0] == pytest.approx(
        0.40 - report.MEASURED_PRIOR
    )


def test_headline_reports_the_rungs_it_is_given():
    """Hardcoding R5a/R5b returned an empty headline for every other experiment."""
    summary = _summary_frame(True)
    summary["rung"] = "R2"
    out = report.headline(summary, _baseline_frame(False), 0.10, rungs=("R2",))
    assert set(out) == {"R2"}
    assert out["R2"]["best_arm"] == "tabular"
    assert report.headline(summary, _baseline_frame(False), 0.10) == {}


def _kfold_per_fold() -> pd.DataFrame:
    """A k-fold rung: every group appears in every fold, as E1's R1 and R2 do."""
    rows = []
    for arm, offset in (("tabular", 0.0), ("llr_only", 0.15), ("emb_only", -0.05)):
        for fold in range(3):
            for i, group in enumerate(("s1", "s2", "s3", "s4", "s5", "s6")):
                rows.append({"rung": "R1", "arm": arm, "family": "random_forest",
                             "fold": f"R1:{fold}", "group": group,
                             "spearman": 0.1 * i + 0.03 * fold + offset})
    return pd.DataFrame(rows)


def test_paired_family_is_invariant_to_row_order():
    """The pairing must key on the group, not on where the row happens to sit.

    Keyed on (family, fold) alone the index repeats once per group on a k-fold
    rung, so `.loc` returns rows in storage order and the paired differences
    come out aligned only by luck. Shuffling the input must change nothing.
    """
    frame = _kfold_per_fold()
    ordered = report.paired_family(frame, "R1", "tabular", 0.05)
    shuffled = report.paired_family(
        frame.sample(frac=1.0, random_state=0).reset_index(drop=True),
        "R1", "tabular", 0.05,
    )

    assert not ordered.empty
    assert set(ordered["n_pairs"]) == {18}
    key = ["arm", "family"]
    left = ordered.sort_values(key).reset_index(drop=True)
    right = shuffled.sort_values(key).reset_index(drop=True)
    for column in ("n_pairs", "mean_difference", "p_value", "p_adjusted"):
        np.testing.assert_allclose(left[column].to_numpy(float),
                                   right[column].to_numpy(float), rtol=0, atol=1e-12)


def test_pooled_bh_is_stricter_than_correcting_each_rung_alone():
    """Pooling is the conservative reading of an unreconstructable family.

    Section 9 declares 60 tests but enumerates neither the arms nor the rungs,
    so the per-rung tables must not be presented as the declared correction:
    splitting one family into four makes a borderline p-value look significant.
    """
    rng = np.random.default_rng(0)
    # Only rung A holds a small p-value. B and C enlarge the family without
    # contributing one, which is exactly what splitting the family conceals.
    p_values = {"A": np.r_[0.004, np.linspace(0.5, 0.9, 9)],
                "B": np.linspace(0.4, 0.95, 10),
                "C": np.linspace(0.45, 0.99, 10)}
    tables = {
        rung: pd.DataFrame({
            "rung": rung, "arm": [f"arm{i}" for i in range(10)],
            "family": "random_forest", "reference": "tabular", "n_pairs": 7,
            "mean_difference": rng.normal(size=10), "p_value": values,
        })
        for rung, values in p_values.items()
    }

    pooled = report.bh_across_family(tables, 0.05)
    assert len(pooled) == 30
    assert set(pooled["family_size"]) == {30}

    per_rung = sum(
        int(metrics.benjamini_hochberg(t["p_value"], 0.05)["significant"].sum())
        for t in tables.values()
    )
    assert int(pooled["significant_in_family"].sum()) < per_rung


def test_pooled_bh_skips_experiments_that_produced_no_tests():
    """An experiment still running contributes an empty table, not a crash."""
    table = pd.DataFrame({
        "rung": "R5a", "arm": ["emb_only"], "family": "random_forest",
        "reference": "tabular", "n_pairs": 7, "mean_difference": [0.2],
        "p_value": [0.01],
    })
    pooled = report.bh_across_family({"e2:R5a": table, "e1:R1": pd.DataFrame()}, 0.05)
    assert list(pooled["experiment"]) == ["e2:R5a"]
    assert report.bh_across_family({"e1:R1": pd.DataFrame()}, 0.05).empty


def test_predicted_ranks_of_true_top_k_locates_the_best_items():
    """A perfect ranker puts them first, a reversed one puts them last."""
    y = np.arange(100, dtype=float)
    assert list(metrics.predicted_ranks_of_true_top_k(y, y, 5)) == [0, 1, 2, 3, 4]
    assert list(metrics.predicted_ranks_of_true_top_k(y, -y, 5)) == [95, 96, 97, 98, 99]


def test_predicted_ranks_separate_a_top_of_list_failure_from_a_metric_floor():
    """The case this metric exists for: good overall order, best items missed.

    Precision at 5 is zero both when the model buries the best items and when
    the group is merely large, so enrichment alone cannot tell them apart.
    """
    n = 1000
    y = np.arange(n, dtype=float)
    # Predicts the order well except that the true top five are pushed to mid-list.
    pred = y.copy()
    pred[-5:] = np.linspace(n / 2, n / 2 + 4, 5)

    assert metrics.precision_at_k(y, pred, 5) == 0.0
    ranks = metrics.predicted_ranks_of_true_top_k(y, pred, 5)
    assert len(ranks) == 5
    assert ranks.min() > 400 and ranks.max() < 600
    assert metrics.spearman(y, pred) > 0.95


def test_predicted_ranks_are_empty_when_the_group_is_smaller_than_k():
    assert len(metrics.predicted_ranks_of_true_top_k([1.0, 2.0], [1.0, 2.0], 5)) == 0
    assert len(metrics.predicted_ranks_of_true_top_k([1.0, 2.0], [1.0, 2.0], 0)) == 0
