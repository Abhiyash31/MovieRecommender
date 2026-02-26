"""
Tests for utils/evaluation.py

Strategy
--------
* sys.path is set by conftest.py (backend/app is importable).
* All split / metric / prediction tests are pure DataFrame or pure-function
  tests — no database is touched.
* Orchestrator tests (evaluate_user_cf, evaluate_item_cf) pass pre-built
  DataFrames directly — run_evaluation() is NOT called in unit tests.
* run_evaluation() is covered by lightweight integration tests that
  monkeypatch pre.load_ratings and the in-memory neighbor builders so
  no real DB connection is needed.

Run from the backend/ directory:
    pytest tests/test_evaluation.py -v
"""

import math
from datetime import datetime, timezone

import pandas as pd
import pytest

import utils.evaluation as eval_module
from utils.evaluation import (
    split_train_test,
    predict_user_cf,
    predict_item_cf,
    compute_mae,
    compute_rmse,
    compute_coverage,
    evaluate_user_cf,
    evaluate_item_cf,
    run_evaluation,
    RATING_MIN,
    RATING_MAX,
)

FIXED_DT = datetime(2020, 1, 1, tzinfo=timezone.utc)
EXPECTED_KEYS = {"algorithm", "n_test_pairs", "n_predicted", "coverage", "mae", "rmse"}


# ─────────────────────────────────────────────────────────────────────────────
# Shared fixtures for orchestrator / integration tests
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def small_train_df():
    """3 users × 3–4 movies each; provides training ratings for orchestrator tests."""
    return pd.DataFrame({
        "user_id":  [1, 1, 1,   2, 2, 2,   3, 3, 3],
        "movie_id": [101, 102, 103, 101, 102, 104, 101, 103, 104],
        "rating":   [4.0, 3.0, 5.0, 3.5, 4.0, 3.0, 4.5, 4.0, 3.5],
    })


@pytest.fixture
def small_test_df():
    """2 held-out test pairs, one per user."""
    return pd.DataFrame({
        "user_id":  [1, 2],
        "movie_id": [104, 103],
        "rating":   [4.0, 3.5],
    })


@pytest.fixture
def user_neighbors_df():
    """Pre-built user–user neighbor table for orchestrator tests."""
    return pd.DataFrame({
        "user_id":          [1, 1, 2],
        "neighbor_user_id": [2, 3, 1],
        "similarity":       [0.8, 0.7, 0.8],
        "overlap_count":    [3, 3, 3],
        "rank":             [1, 2, 1],
    })


@pytest.fixture
def item_neighbors_df():
    """Pre-built item–item neighbor table for orchestrator tests."""
    return pd.DataFrame({
        "movie_id":          [101, 101, 102],
        "neighbor_movie_id": [102, 103, 104],
        "similarity":        [0.9, 0.8, 0.7],
        "overlap_count":     [3, 3, 3],
        "rank":              [1, 2, 1],
    })


# ─────────────────────────────────────────────────────────────────────────────
# 1. split_train_test tests
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def split_ratings_df():
    """
    Users 1–3 have 5 ratings each (splittable).
    User 4 has only 3 ratings — n_train after split = 2 < MIN_TRAIN_RATINGS=3,
    so user 4 must stay entirely in train.
    """
    rows = []
    for uid in [1, 2, 3]:
        for mid in [101, 102, 103, 104, 105]:
            rows.append({"user_id": uid, "movie_id": mid, "rating": 3.5})
    for mid in [101, 102, 103]:
        rows.append({"user_id": 4, "movie_id": mid, "rating": 3.5})
    return pd.DataFrame(rows)


class TestSplitTrainTest:

    def test_no_overlap_between_train_and_test(self, split_ratings_df):
        train, test = split_train_test(split_ratings_df)
        train_pairs = set(zip(train["user_id"], train["movie_id"]))
        test_pairs = set(zip(test["user_id"], test["movie_id"]))
        assert train_pairs.isdisjoint(test_pairs)

    def test_every_test_user_has_train_ratings(self, split_ratings_df):
        train, test = split_train_test(split_ratings_df)
        test_users = set(test["user_id"].unique())
        train_users = set(train["user_id"].unique())
        assert test_users.issubset(train_users)

    def test_approximate_split_ratio(self, split_ratings_df):
        """Each splittable user's test-row count is within 1 of ceil(n * 0.2)."""
        train, test = split_train_test(split_ratings_df, test_fraction=0.2)
        for uid in [1, 2, 3]:
            n = len(split_ratings_df[split_ratings_df["user_id"] == uid])
            expected = math.ceil(n * 0.2)
            actual = len(test[test["user_id"] == uid])
            assert abs(actual - expected) <= 1

    def test_users_with_too_few_ratings_stay_in_train(self, split_ratings_df):
        """User 4 (3 ratings) cannot spare 1 for test without dropping below min_train_ratings."""
        _, test = split_train_test(split_ratings_df)
        assert 4 not in test["user_id"].values

    def test_random_state_is_deterministic(self, split_ratings_df):
        """Same random_state produces identical splits on repeated calls."""
        train_a, test_a = split_train_test(split_ratings_df, random_state=99)
        train_b, test_b = split_train_test(split_ratings_df, random_state=99)
        pd.testing.assert_frame_equal(
            train_a.sort_values(["user_id", "movie_id"]).reset_index(drop=True),
            train_b.sort_values(["user_id", "movie_id"]).reset_index(drop=True),
        )
        pd.testing.assert_frame_equal(
            test_a.sort_values(["user_id", "movie_id"]).reset_index(drop=True),
            test_b.sort_values(["user_id", "movie_id"]).reset_index(drop=True),
        )

    def test_empty_df_returns_empty_splits(self):
        empty = pd.DataFrame(columns=["user_id", "movie_id", "rating"])
        train, test = split_train_test(empty)
        assert len(train) == 0
        assert len(test) == 0


# ─────────────────────────────────────────────────────────────────────────────
# 2. Metric tests
# ─────────────────────────────────────────────────────────────────────────────

class TestMetrics:

    def test_mae_single_pair(self):
        # |4.0 - 3.0| = 1.0
        assert compute_mae([(4.0, 3.0)]) == pytest.approx(1.0)

    def test_mae_multiple_pairs(self):
        # |4-3| + |2-4| + |5-3.5| = 1.0 + 2.0 + 1.5 = 4.5 / 3 = 1.5
        assert compute_mae([(4.0, 3.0), (2.0, 4.0), (5.0, 3.5)]) == pytest.approx(1.5)

    def test_rmse_single_pair(self):
        # sqrt((4.0 - 3.0)^2) = 1.0
        assert compute_rmse([(4.0, 3.0)]) == pytest.approx(1.0)

    def test_rmse_multiple_pairs(self):
        # (4-2)^2=4, (3-3)^2=0 → mean=2.0 → sqrt(2)
        assert compute_rmse([(4.0, 2.0), (3.0, 3.0)]) == pytest.approx(math.sqrt(2.0))

    def test_mae_rmse_empty_returns_nan(self):
        assert math.isnan(compute_mae([]))
        assert math.isnan(compute_rmse([]))

    def test_coverage_full(self):
        assert compute_coverage(5, 5) == pytest.approx(1.0)

    def test_coverage_partial(self):
        assert compute_coverage(3, 10) == pytest.approx(0.3)

    def test_coverage_zero_total(self):
        assert compute_coverage(0, 0) == pytest.approx(0.0)


# ─────────────────────────────────────────────────────────────────────────────
# 3. predict_user_cf tests
# ─────────────────────────────────────────────────────────────────────────────

class TestPredictUserCF:

    def test_user_cf_formula_single_neighbor(self):
        """score = user_mean + sim*(r_v - mu_v) / |sim| = 3.0 + 1.0 = 4.0"""
        result = predict_user_cf(
            movie_id=101,
            user_mean=3.0,
            user_ratings={},
            neighbors=[(2, 0.8)],
            neighbor_ratings={2: {101: 4.0}},
            neighbor_means={2: 3.0},
        )
        assert result == pytest.approx(4.0)

    def test_user_cf_formula_two_neighbors(self):
        """Weighted avg: 3.0 + (0.8*1.5 + 0.6*(-1.0)) / (0.8+0.6) = 3.0 + 3/7"""
        result = predict_user_cf(
            movie_id=101,
            user_mean=3.0,
            user_ratings={},
            neighbors=[(2, 0.8), (3, 0.6)],
            neighbor_ratings={2: {101: 4.5}, 3: {101: 2.0}},
            neighbor_means={2: 3.0, 3: 3.0},
        )
        assert result == pytest.approx(3.0 + 3 / 7)

    def test_user_cf_returns_none_when_no_neighbor_rated_item(self):
        """No neighbor has rated movie 101 → None."""
        result = predict_user_cf(
            movie_id=101,
            user_mean=3.0,
            user_ratings={},
            neighbors=[(2, 0.8)],
            neighbor_ratings={2: {999: 4.0}},
            neighbor_means={2: 3.0},
        )
        assert result is None

    def test_user_cf_clamps_above_max(self):
        """Score 8.0 is clamped down to RATING_MAX (5.0)."""
        result = predict_user_cf(
            movie_id=101,
            user_mean=5.0,
            user_ratings={},
            neighbors=[(2, 1.0)],
            neighbor_ratings={2: {101: 5.0}},
            neighbor_means={2: 2.0},  # centered = 5.0 - 2.0 = 3.0 → score = 8.0
        )
        assert result == pytest.approx(RATING_MAX)

    def test_user_cf_clamps_below_min(self):
        """Score -2.0 is clamped up to RATING_MIN (0.5)."""
        result = predict_user_cf(
            movie_id=101,
            user_mean=0.5,
            user_ratings={},
            neighbors=[(2, 1.0)],
            neighbor_ratings={2: {101: 0.5}},
            neighbor_means={2: 3.0},  # centered = 0.5 - 3.0 = -2.5 → score = -2.0
        )
        assert result == pytest.approx(RATING_MIN)

    def test_user_cf_excludes_seen_items_from_candidates(self):
        """Movie already in user_ratings is filtered out and returns None."""
        result = predict_user_cf(
            movie_id=101,
            user_mean=3.0,
            user_ratings={101: 4.0},   # 101 is already seen
            neighbors=[(2, 0.8)],
            neighbor_ratings={2: {101: 5.0}},
            neighbor_means={2: 3.0},
        )
        assert result is None


# ─────────────────────────────────────────────────────────────────────────────
# 4. predict_item_cf tests
# ─────────────────────────────────────────────────────────────────────────────

class TestPredictItemCF:

    def test_item_cf_formula_single_neighbor(self):
        """score = user_mean + sim*(r_u_rated - user_mean) / |sim| = 3.0 + 1.0 = 4.0"""
        result = predict_item_cf(
            user_id=1,
            movie_id=102,
            user_mean=3.0,
            user_ratings={101: 4.0},          # user rated movie 101
            item_neighbors={101: [(102, 0.9)]}, # movie 101 neighbors movie 102
        )
        assert result == pytest.approx(4.0)

    def test_item_cf_formula_two_contributions(self):
        """Two rated items contribute:
        (0.8*1.0 + 0.6*(-1.0)) / (0.8+0.6) = 0.2/1.4 = 1/7  →  3.0 + 1/7"""
        result = predict_item_cf(
            user_id=1,
            movie_id=103,
            user_mean=3.0,
            user_ratings={101: 4.0, 102: 2.0},
            item_neighbors={101: [(103, 0.8)], 102: [(103, 0.6)]},
        )
        assert result == pytest.approx(3.0 + 1 / 7)

    def test_item_cf_returns_none_when_no_item_neighbor_rated(self):
        """No rated item has movie 102 as a neighbor → None."""
        result = predict_item_cf(
            user_id=1,
            movie_id=102,
            user_mean=3.0,
            user_ratings={101: 4.0},
            item_neighbors={101: [(999, 0.9)]},  # 101 neighbors 999, not 102
        )
        assert result is None

    def test_item_cf_excludes_seen_items_from_candidates(self):
        """Movie already in user_ratings cannot appear as a candidate."""
        # Movie 102 IS in user_ratings (seen), so even though 101 neighbors it,
        # gather_item_cf_candidates filters it out → scores.get(102) = None
        result = predict_item_cf(
            user_id=1,
            movie_id=102,
            user_mean=3.0,
            user_ratings={101: 4.0, 102: 3.0},  # 102 already seen
            item_neighbors={101: [(102, 0.9)]},
        )
        assert result is None


# ─────────────────────────────────────────────────────────────────────────────
# 5. evaluate_user_cf tests
# ─────────────────────────────────────────────────────────────────────────────

class TestEvaluateUserCF:

    def test_evaluate_user_cf_result_keys(self, small_train_df, small_test_df, user_neighbors_df):
        result = evaluate_user_cf(small_train_df, small_test_df, user_neighbors_df)
        assert set(result.keys()) == EXPECTED_KEYS

    def test_evaluate_user_cf_algorithm_label(self, small_train_df, small_test_df, user_neighbors_df):
        result = evaluate_user_cf(small_train_df, small_test_df, user_neighbors_df)
        assert result["algorithm"] == "user_cf"

    def test_evaluate_user_cf_n_test_pairs_correct(self, small_train_df, small_test_df, user_neighbors_df):
        result = evaluate_user_cf(small_train_df, small_test_df, user_neighbors_df)
        assert result["n_test_pairs"] == len(small_test_df)

    def test_evaluate_user_cf_coverage_within_bounds(self, small_train_df, small_test_df, user_neighbors_df):
        result = evaluate_user_cf(small_train_df, small_test_df, user_neighbors_df)
        assert 0.0 <= result["coverage"] <= 1.0

    def test_evaluate_user_cf_n_predicted_le_n_test_pairs(self, small_train_df, small_test_df, user_neighbors_df):
        result = evaluate_user_cf(small_train_df, small_test_df, user_neighbors_df)
        assert result["n_predicted"] <= result["n_test_pairs"]


# ─────────────────────────────────────────────────────────────────────────────
# 6. evaluate_item_cf tests
# ─────────────────────────────────────────────────────────────────────────────

class TestEvaluateItemCF:

    def test_evaluate_item_cf_result_keys(self, small_train_df, small_test_df, item_neighbors_df):
        result = evaluate_item_cf(small_train_df, small_test_df, item_neighbors_df)
        assert set(result.keys()) == EXPECTED_KEYS

    def test_evaluate_item_cf_algorithm_label(self, small_train_df, small_test_df, item_neighbors_df):
        result = evaluate_item_cf(small_train_df, small_test_df, item_neighbors_df)
        assert result["algorithm"] == "item_cf"

    def test_evaluate_item_cf_mae_finite(self, small_train_df, small_test_df, item_neighbors_df):
        """With this fixture, both test pairs are predictable → MAE is finite."""
        result = evaluate_item_cf(small_train_df, small_test_df, item_neighbors_df)
        assert math.isfinite(result["mae"])

    def test_evaluate_item_cf_coverage_within_bounds(self, small_train_df, small_test_df, item_neighbors_df):
        result = evaluate_item_cf(small_train_df, small_test_df, item_neighbors_df)
        assert 0.0 <= result["coverage"] <= 1.0


# ─────────────────────────────────────────────────────────────────────────────
# 7. Both algorithms comparable
# ─────────────────────────────────────────────────────────────────────────────

class TestBothAlgorithms:

    def test_both_algorithms_comparable_in_results_dict(
        self, small_train_df, small_test_df, user_neighbors_df, item_neighbors_df
    ):
        user_result = evaluate_user_cf(small_train_df, small_test_df, user_neighbors_df)
        item_result = evaluate_item_cf(small_train_df, small_test_df, item_neighbors_df)
        combined = {"user_cf": user_result, "item_cf": item_result}
        assert set(combined.keys()) == {"user_cf", "item_cf"}
        for key in ("user_cf", "item_cf"):
            assert set(combined[key].keys()) == EXPECTED_KEYS

    def test_both_have_same_n_test_pairs(
        self, small_train_df, small_test_df, user_neighbors_df, item_neighbors_df
    ):
        user_result = evaluate_user_cf(small_train_df, small_test_df, user_neighbors_df)
        item_result = evaluate_item_cf(small_train_df, small_test_df, item_neighbors_df)
        assert user_result["n_test_pairs"] == item_result["n_test_pairs"]


# ─────────────────────────────────────────────────────────────────────────────
# 8. run_evaluation integration tests (monkeypatches load_ratings + builders)
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def integration_ratings_df():
    """
    6 users × 6 movies = 36 rows.
    Every user has 6 ratings (>= min_user_ratings=5).
    Every movie has 6 ratings (>= min_item_ratings=5).
    After 20% split each user keeps 4 train / 2 test rows (4 >= MIN_TRAIN_RATINGS=3).
    """
    rows = []
    for uid in range(1, 7):
        for mid in range(101, 107):
            rows.append({"user_id": uid, "movie_id": mid, "rating": 3.5, "rated_at": FIXED_DT})
    return pd.DataFrame(rows)


class TestRunEvaluation:

    def test_run_evaluation_returns_both_algorithm_keys(
        self, monkeypatch, integration_ratings_df, user_neighbors_df, item_neighbors_df
    ):
        monkeypatch.setattr(eval_module.pre, "load_ratings", lambda: integration_ratings_df)
        monkeypatch.setattr(eval_module, "build_user_neighbors_in_memory", lambda *a, **kw: user_neighbors_df)
        monkeypatch.setattr(eval_module, "build_item_neighbors_in_memory", lambda *a, **kw: item_neighbors_df)

        result = run_evaluation()

        assert set(result.keys()) == {"user_cf", "item_cf"}

    def test_run_evaluation_sub_dicts_have_required_keys(
        self, monkeypatch, integration_ratings_df, user_neighbors_df, item_neighbors_df
    ):
        monkeypatch.setattr(eval_module.pre, "load_ratings", lambda: integration_ratings_df)
        monkeypatch.setattr(eval_module, "build_user_neighbors_in_memory", lambda *a, **kw: user_neighbors_df)
        monkeypatch.setattr(eval_module, "build_item_neighbors_in_memory", lambda *a, **kw: item_neighbors_df)

        result = run_evaluation()

        for key in ("user_cf", "item_cf"):
            assert set(result[key].keys()) == EXPECTED_KEYS

    def test_run_evaluation_n_test_pairs_positive(
        self, monkeypatch, integration_ratings_df, user_neighbors_df, item_neighbors_df
    ):
        """After a real split, both algorithms see > 0 test pairs."""
        monkeypatch.setattr(eval_module.pre, "load_ratings", lambda: integration_ratings_df)
        monkeypatch.setattr(eval_module, "build_user_neighbors_in_memory", lambda *a, **kw: user_neighbors_df)
        monkeypatch.setattr(eval_module, "build_item_neighbors_in_memory", lambda *a, **kw: item_neighbors_df)

        result = run_evaluation()

        assert result["user_cf"]["n_test_pairs"] > 0
        assert result["item_cf"]["n_test_pairs"] > 0
