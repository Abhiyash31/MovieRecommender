"""
Tests for utils/recommendations.py

Strategy
--------
* sys.path is set by conftest.py (backend/app is importable).
* A session-scoped in-memory SQLite engine is created here (DDL runs once).
* StaticPool ensures all sessions share the same physical connection.
* `clear_tables` (autouse) wipes all rows after every test.
* `patch_recs_db` replaces the `get_db` name that recommendations.py imported
  directly from `db` at import time (from db import get_db).
* Pure-computation tests (gather_*, score_*, clamp_*, rank_*, build_result)
  never touch the database and request no DB fixtures.

Run from the backend/ directory:
    pytest tests/test_recommendations.py -v
"""

import pytest
from datetime import datetime, timezone

import pandas as pd
from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import data.models as models
from data.models import Base, User, Movie, Rating, UserStat, ItemStat, UserNeighbor, ItemNeighbor
import utils.recommendations as recs
from utils.recommendations import (
    # DB loaders
    load_user_ratings,
    load_user_mean,
    load_user_neighbors,
    load_multi_user_ratings,
    load_multi_user_means,
    load_multi_item_neighbors,
    load_popularity_fallback,
    # Pure computation
    gather_user_cf_candidates,
    gather_item_cf_candidates,
    score_candidates,
    clamp_scores,
    rank_scores,
    build_result,
    # Orchestrators
    recommend_user_cf,
    recommend_item_cf,
    # Constants
    RATING_MIN,
    RATING_MAX,
    TOP_N_DEFAULT,
)

FIXED_DT = datetime(2020, 1, 1, tzinfo=timezone.utc)


# ─────────────────────────────────────────────────────────────────────────────
# Engine / session / cleanup fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def test_engine():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def _enable_fk(dbapi_conn, _record):
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(bind=engine)
    yield engine
    Base.metadata.drop_all(bind=engine)
    engine.dispose()


@pytest.fixture
def session(test_engine):
    TestSession = sessionmaker(bind=test_engine)
    s = TestSession()
    yield s
    s.close()


@pytest.fixture(autouse=True)
def clear_tables(test_engine):
    yield
    with test_engine.connect() as conn:
        conn.execute(text("PRAGMA foreign_keys=OFF"))
        for table in reversed(Base.metadata.sorted_tables):
            conn.execute(table.delete())
        conn.execute(text("PRAGMA foreign_keys=ON"))
        conn.commit()


@pytest.fixture
def patch_recs_db(monkeypatch, test_engine):
    """
    Replaces the `get_db` name that recommendations.py bound at import time.
    Each call returns a fresh session from the in-memory test engine.
    """
    TestSession = sessionmaker(bind=test_engine)
    monkeypatch.setattr(recs, "get_db", lambda: TestSession())


# ─────────────────────────────────────────────────────────────────────────────
# Small helper constructors
# ─────────────────────────────────────────────────────────────────────────────

def _user(uid):
    return User(user_id=uid)

def _movie(mid):
    return Movie(movie_id=mid, title=f"Movie {mid}")

def _rating(uid, mid, r):
    return Rating(user_id=uid, movie_id=mid, rating=r, rated_at=FIXED_DT)

def _user_stat(uid, mean, count=10, std=1.0):
    return UserStat(user_id=uid, mean_rating=mean, rating_count=count, std_rating=std)

def _item_stat(mid, mean, count=10, std=1.0):
    return ItemStat(movie_id=mid, mean_rating=mean, rating_count=count, std_rating=std)

def _user_neighbor(uid, nid, sim, rank, overlap=5):
    return UserNeighbor(user_id=uid, neighbor_user_id=nid, similarity=sim,
                        overlap_count=overlap, rank=rank)

def _item_neighbor(mid, nmid, sim, rank, overlap=5):
    return ItemNeighbor(movie_id=mid, neighbor_movie_id=nmid, similarity=sim,
                        overlap_count=overlap, rank=rank)

def _seed(session, *obj_lists):
    """Insert all object lists in order (FK-safe) and commit."""
    for objs in obj_lists:
        for obj in objs:
            session.add(obj)
    session.commit()


# ─────────────────────────────────────────────────────────────────────────────
# 1. Constants
# ─────────────────────────────────────────────────────────────────────────────

class TestConstants:
    def test_rating_min_positive(self):
        assert RATING_MIN > 0

    def test_rating_max_above_min(self):
        assert RATING_MAX > RATING_MIN

    def test_top_n_default_positive(self):
        assert TOP_N_DEFAULT > 0


# ─────────────────────────────────────────────────────────────────────────────
# 2. gather_user_cf_candidates (pure)
# ─────────────────────────────────────────────────────────────────────────────

class TestGatherUserCFCandidates:

    def test_seen_movies_excluded(self):
        """Movies already rated by user must not appear as candidates."""
        neighbors = [(2, 0.8)]
        neighbor_ratings = {2: {101: 4.0, 102: 3.0}}
        neighbor_means = {2: 3.0}
        seen = {101}
        result = gather_user_cf_candidates(seen, neighbors, neighbor_ratings, neighbor_means)
        assert 101 not in result
        assert 102 in result

    def test_centered_rating_computed_correctly(self):
        """centered_r_vi = r_vi - mu_v."""
        neighbors = [(2, 0.9)]
        neighbor_ratings = {2: {101: 4.0}}
        neighbor_means = {2: 3.0}
        result = gather_user_cf_candidates(set(), neighbors, neighbor_ratings, neighbor_means)
        assert result[101] == [(0.9, 1.0)]  # 4.0 - 3.0 = 1.0

    def test_multiple_neighbors_accumulate_contributions(self):
        """If two neighbors both rated movie 101, both contribute."""
        neighbors = [(2, 0.8), (3, 0.6)]
        neighbor_ratings = {2: {101: 4.0}, 3: {101: 5.0}}
        neighbor_means = {2: 3.0, 3: 4.0}
        result = gather_user_cf_candidates(set(), neighbors, neighbor_ratings, neighbor_means)
        assert len(result[101]) == 2
        assert (0.8, 1.0) in result[101]   # 4.0 - 3.0
        assert (0.6, 1.0) in result[101]   # 5.0 - 4.0

    def test_missing_neighbor_mean_defaults_to_zero(self):
        """Neighbor with no entry in neighbor_means uses mu_v = 0.0."""
        neighbors = [(2, 0.5)]
        neighbor_ratings = {2: {101: 3.5}}
        result = gather_user_cf_candidates(set(), neighbors, neighbor_ratings, {})
        # centered = 3.5 - 0.0 = 3.5
        assert result[101] == [(0.5, 3.5)]

    def test_empty_neighbors_returns_empty(self):
        result = gather_user_cf_candidates({101}, [], {2: {101: 4.0}}, {2: 3.0})
        assert result == {}

    def test_neighbor_with_no_ratings_skipped(self):
        neighbors = [(2, 0.8)]
        result = gather_user_cf_candidates(set(), neighbors, {}, {2: 3.0})
        assert result == {}

    def test_output_excludes_all_seen(self):
        """All candidate movies must be genuinely unseen."""
        neighbors = [(2, 0.8)]
        neighbor_ratings = {2: {101: 4.0, 102: 3.0, 103: 5.0}}
        seen = {101, 102}
        result = gather_user_cf_candidates(seen, neighbors, neighbor_ratings, {2: 3.5})
        assert set(result.keys()) == {103}


# ─────────────────────────────────────────────────────────────────────────────
# 3. gather_item_cf_candidates (pure)
# ─────────────────────────────────────────────────────────────────────────────

class TestGatherItemCFCandidates:

    def test_seen_movies_excluded(self):
        """Neighbor movies already rated by user must not appear as candidates."""
        user_ratings = {101: 4.0}
        item_neighbors = {101: [(102, 0.8), (103, 0.7)]}
        seen = {101, 102}
        result = gather_item_cf_candidates(seen, user_ratings, 3.0, item_neighbors)
        assert 102 not in result
        assert 103 in result

    def test_centered_rating_computed_correctly(self):
        """centered_r_uj = r_uj - mu_u."""
        user_ratings = {101: 4.5}
        item_neighbors = {101: [(102, 0.7)]}
        result = gather_item_cf_candidates(set(), user_ratings, 3.0, item_neighbors)
        assert result[102] == [(0.7, 1.5)]  # 4.5 - 3.0 = 1.5

    def test_multiple_rated_items_accumulate_contributions(self):
        """Two rated items both neighboring movie 104 → two contributions."""
        user_ratings = {101: 4.0, 103: 5.0}
        item_neighbors = {101: [(104, 0.7)], 103: [(104, 0.6)]}
        result = gather_item_cf_candidates(set(), user_ratings, 4.0, item_neighbors)
        assert len(result[104]) == 2
        assert (0.7, 0.0) in result[104]   # 4.0 - 4.0
        assert (0.6, 1.0) in result[104]   # 5.0 - 4.0

    def test_no_item_neighbors_returns_empty(self):
        user_ratings = {101: 4.0}
        result = gather_item_cf_candidates(set(), user_ratings, 3.0, {})
        assert result == {}

    def test_empty_user_ratings_returns_empty(self):
        item_neighbors = {101: [(102, 0.8)]}
        result = gather_item_cf_candidates(set(), {}, 3.0, item_neighbors)
        assert result == {}

    def test_all_neighbors_already_seen(self):
        user_ratings = {101: 4.0}
        item_neighbors = {101: [(102, 0.8)]}
        seen = {101, 102}
        result = gather_item_cf_candidates(seen, user_ratings, 3.0, item_neighbors)
        assert result == {}


# ─────────────────────────────────────────────────────────────────────────────
# 4. score_candidates (pure)
# ─────────────────────────────────────────────────────────────────────────────

class TestScoreCandidates:

    def test_formula_correctness_single_contribution(self):
        """
        user_mean=3.0, one contribution: sim=0.4, centered_r=2.0
        score = 3.0 + (0.4 * 2.0) / 0.4 = 3.0 + 2.0 = 5.0
        """
        candidates = {102: [(0.4, 2.0)]}
        result = score_candidates(3.0, candidates)
        assert result[102] == pytest.approx(5.0)

    def test_formula_correctness_two_contributions(self):
        """
        user_mean=3.0
        movie 101: sim=[0.8, 0.6], centered_r=[1.0, -0.5]
        weighted_sum = 0.8*1.0 + 0.6*(-0.5) = 0.8 - 0.3 = 0.5
        abs_sim_sum = 0.8 + 0.6 = 1.4
        score = 3.0 + 0.5/1.4
        """
        candidates = {101: [(0.8, 1.0), (0.6, -0.5)]}
        result = score_candidates(3.0, candidates)
        assert result[101] == pytest.approx(3.0 + 0.5 / 1.4, abs=1e-9)

    def test_zero_abs_sim_sum_drops_candidate(self):
        """A candidate with all-zero similarities must be dropped."""
        candidates = {101: [(0.0, 2.0), (0.0, -1.0)]}
        result = score_candidates(3.0, candidates)
        assert 101 not in result

    def test_empty_candidates_returns_empty(self):
        assert score_candidates(3.0, {}) == {}

    def test_multiple_candidates_scored_independently(self):
        candidates = {
            101: [(0.8, 1.0)],
            102: [(0.5, -1.0)],
        }
        result = score_candidates(3.0, candidates)
        assert result[101] == pytest.approx(3.0 + 1.0)
        assert result[102] == pytest.approx(3.0 - 1.0)

    def test_negative_centered_rating_lowers_score(self):
        """Negative contribution pushes score below user_mean."""
        candidates = {101: [(0.8, -2.0)]}
        result = score_candidates(4.0, candidates)
        assert result[101] < 4.0

    def test_positive_centered_rating_raises_score(self):
        """Positive contribution pushes score above user_mean."""
        candidates = {101: [(0.8, 2.0)]}
        result = score_candidates(3.0, candidates)
        assert result[101] > 3.0


# ─────────────────────────────────────────────────────────────────────────────
# 5. clamp_scores (pure)
# ─────────────────────────────────────────────────────────────────────────────

class TestClampScores:

    def test_clamps_above_max(self):
        result = clamp_scores({101: RATING_MAX + 1.0})
        assert result[101] == RATING_MAX

    def test_clamps_below_min(self):
        result = clamp_scores({101: RATING_MIN - 1.0})
        assert result[101] == RATING_MIN

    def test_in_range_unchanged(self):
        mid_score = (RATING_MIN + RATING_MAX) / 2
        result = clamp_scores({101: mid_score})
        assert result[101] == pytest.approx(mid_score)

    def test_boundary_values_unchanged(self):
        result = clamp_scores({101: RATING_MIN, 102: RATING_MAX})
        assert result[101] == pytest.approx(RATING_MIN)
        assert result[102] == pytest.approx(RATING_MAX)

    def test_empty_dict_returns_empty(self):
        assert clamp_scores({}) == {}

    def test_multiple_scores_all_clamped(self):
        result = clamp_scores({101: 0.0, 102: 3.0, 103: 99.0})
        assert result[101] == RATING_MIN
        assert result[102] == pytest.approx(3.0)
        assert result[103] == RATING_MAX


# ─────────────────────────────────────────────────────────────────────────────
# 6. rank_scores (pure)
# ─────────────────────────────────────────────────────────────────────────────

class TestRankScores:

    def test_sorted_descending(self):
        scores = {101: 3.0, 102: 4.5, 103: 2.0}
        result = rank_scores(scores, limit=10)
        ranks = [mid for mid, _ in result]
        assert ranks == [102, 101, 103]

    def test_limit_applied(self):
        scores = {101: 4.0, 102: 3.5, 103: 3.0, 104: 2.5}
        result = rank_scores(scores, limit=2)
        assert len(result) == 2
        assert result[0][0] == 101
        assert result[1][0] == 102

    def test_tiebreak_by_movie_id_asc(self):
        """Equal scores → lower movie_id comes first."""
        scores = {103: 4.0, 101: 4.0, 102: 4.0}
        result = rank_scores(scores, limit=10)
        movie_ids = [mid for mid, _ in result]
        assert movie_ids == [101, 102, 103]

    def test_scores_preserved_in_output(self):
        scores = {101: 4.2}
        result = rank_scores(scores, limit=10)
        assert result[0][1] == pytest.approx(4.2)

    def test_empty_returns_empty(self):
        assert rank_scores({}, limit=10) == []

    def test_limit_larger_than_input_returns_all(self):
        scores = {101: 4.0, 102: 3.0}
        result = rank_scores(scores, limit=100)
        assert len(result) == 2


# ─────────────────────────────────────────────────────────────────────────────
# 7. build_result (pure)
# ─────────────────────────────────────────────────────────────────────────────

class TestBuildResult:

    def test_dict_keys_present(self):
        result = build_result([(101, 4.5)], "user_cf")
        assert set(result[0].keys()) == {"movie_id", "score", "reason"}

    def test_values_correct(self):
        result = build_result([(101, 4.5)], "user_cf")
        assert result[0]["movie_id"] == 101
        assert result[0]["score"] == pytest.approx(4.5)
        assert result[0]["reason"] == "user_cf"

    def test_reason_code_preserved(self):
        for code in ("user_cf", "item_cf", "popularity_fallback"):
            r = build_result([(101, 3.0)], code)
            assert r[0]["reason"] == code

    def test_multiple_entries_preserved(self):
        ranked = [(101, 4.5), (102, 3.5)]
        result = build_result(ranked, "item_cf")
        assert len(result) == 2
        assert result[0]["movie_id"] == 101
        assert result[1]["movie_id"] == 102

    def test_empty_ranked_returns_empty(self):
        assert build_result([], "popularity_fallback") == []


# ─────────────────────────────────────────────────────────────────────────────
# 8. DB loaders
# ─────────────────────────────────────────────────────────────────────────────

class TestLoadUserRatings:

    def test_returns_correct_dict(self, session, patch_recs_db):
        _seed(session, [_user(1), _movie(101), _movie(102)],
              [_rating(1, 101, 4.0), _rating(1, 102, 3.0)])
        result = load_user_ratings(1)
        assert result == {101: 4.0, 102: 3.0}

    def test_unknown_user_returns_empty(self, session, patch_recs_db):
        assert load_user_ratings(999) == {}

    def test_only_returns_target_user_ratings(self, session, patch_recs_db):
        _seed(session, [_user(1), _user(2), _movie(101), _movie(102)],
              [_rating(1, 101, 4.0), _rating(2, 102, 3.0)])
        result = load_user_ratings(1)
        assert 102 not in result


class TestLoadUserMean:

    def test_returns_mean_for_known_user(self, session, patch_recs_db):
        _seed(session, [_user(1)], [_user_stat(1, mean=3.5)])
        assert load_user_mean(1) == pytest.approx(3.5)

    def test_returns_none_for_unknown_user(self, session, patch_recs_db):
        assert load_user_mean(999) is None


class TestLoadUserNeighbors:

    def test_returns_neighbors_in_rank_order(self, session, patch_recs_db):
        _seed(session, [_user(1), _user(2), _user(3)],
              [_user_neighbor(1, 3, 0.6, rank=2),
               _user_neighbor(1, 2, 0.9, rank=1)])
        result = load_user_neighbors(1)
        assert result[0] == (2, pytest.approx(0.9))
        assert result[1] == (3, pytest.approx(0.6))

    def test_unknown_user_returns_empty(self, session, patch_recs_db):
        assert load_user_neighbors(999) == []


class TestLoadMultiUserRatings:

    def test_batches_multiple_users(self, session, patch_recs_db):
        _seed(session, [_user(1), _user(2), _movie(101), _movie(102)],
              [_rating(1, 101, 4.0), _rating(2, 102, 3.0)])
        result = load_multi_user_ratings([1, 2])
        assert result[1] == {101: 4.0}
        assert result[2] == {102: 3.0}

    def test_empty_user_ids_returns_empty(self, session, patch_recs_db):
        assert load_multi_user_ratings([]) == {}

    def test_missing_user_absent_from_result(self, session, patch_recs_db):
        result = load_multi_user_ratings([999])
        assert 999 not in result


class TestLoadMultiUserMeans:

    def test_batches_multiple_users(self, session, patch_recs_db):
        _seed(session, [_user(1), _user(2)],
              [_user_stat(1, mean=3.0), _user_stat(2, mean=4.0)])
        result = load_multi_user_means([1, 2])
        assert result[1] == pytest.approx(3.0)
        assert result[2] == pytest.approx(4.0)

    def test_empty_returns_empty(self, session, patch_recs_db):
        assert load_multi_user_means([]) == {}


class TestLoadMultiItemNeighbors:

    def test_batches_multiple_movies(self, session, patch_recs_db):
        _seed(session, [_movie(101), _movie(102), _movie(103), _movie(104)],
              [_item_neighbor(101, 103, 0.8, rank=1),
               _item_neighbor(102, 104, 0.7, rank=1)])
        result = load_multi_item_neighbors([101, 102])
        assert result[101] == [(103, pytest.approx(0.8))]
        assert result[102] == [(104, pytest.approx(0.7))]

    def test_returns_neighbors_in_rank_order(self, session, patch_recs_db):
        _seed(session, [_movie(101), _movie(102), _movie(103)],
              [_item_neighbor(101, 103, 0.5, rank=2),
               _item_neighbor(101, 102, 0.9, rank=1)])
        result = load_multi_item_neighbors([101])
        assert result[101][0] == (102, pytest.approx(0.9))
        assert result[101][1] == (103, pytest.approx(0.5))

    def test_empty_movie_ids_returns_empty(self, session, patch_recs_db):
        assert load_multi_item_neighbors([]) == {}


class TestLoadPopularityFallback:

    def test_sorted_by_rating_count_desc(self, session, patch_recs_db):
        _seed(session, [_movie(101), _movie(102), _movie(103)],
              [_item_stat(101, mean=3.0, count=10),
               _item_stat(102, mean=4.0, count=50),
               _item_stat(103, mean=2.5, count=5)])
        result = load_popularity_fallback(set(), 10)
        movie_ids = [mid for mid, _ in result]
        assert movie_ids == [102, 101, 103]

    def test_exclude_ids_respected(self, session, patch_recs_db):
        _seed(session, [_movie(101), _movie(102)],
              [_item_stat(101, mean=3.0, count=50),
               _item_stat(102, mean=3.0, count=10)])
        result = load_popularity_fallback({101}, 10)
        movie_ids = [mid for mid, _ in result]
        assert 101 not in movie_ids

    def test_limit_applied(self, session, patch_recs_db):
        _seed(session, [_movie(i) for i in [101, 102, 103, 104, 105]],
              [_item_stat(i, mean=3.0, count=10) for i in [101, 102, 103, 104, 105]])
        result = load_popularity_fallback(set(), 3)
        assert len(result) == 3

    def test_score_is_mean_rating(self, session, patch_recs_db):
        _seed(session, [_movie(101)], [_item_stat(101, mean=3.75, count=10)])
        result = load_popularity_fallback(set(), 10)
        assert result[0][1] == pytest.approx(3.75)


# ─────────────────────────────────────────────────────────────────────────────
# 9. recommend_user_cf integration
# ─────────────────────────────────────────────────────────────────────────────

def _seed_user_cf_scenario(session):
    """
    Standard user-CF test scenario:
      Users: 1 (target), 2 (neighbor sim=0.8), 3 (neighbor sim=0.6)
      Movies: 101-103 (seen by user 1); 104-105 (CF candidates); 201-203 (fallback pool)
      UserStats: user1 mean=4.0, user2 mean=3.2, user3 mean=4.75

    Expected CF scores (before clamping):
      Movie 105: 4.0 + (0.8 * (4.0-3.2)) / 0.8 = 4.0 + 0.8 = 4.8
      Movie 104: 4.0 + (0.8*(3.0-3.2) + 0.6*(5.0-4.75)) / (0.8+0.6)
               = 4.0 + (-0.16 + 0.15) / 1.4 ≈ 3.993

    Movies 201-203 exist only in item_stats (never rated) — they are available
    as popularity-fallback candidates when CF produces fewer than `limit` results.
    """
    users = [_user(1), _user(2), _user(3)]
    movies = [_movie(i) for i in [101, 102, 103, 104, 105, 201, 202, 203]]
    ratings = [
        _rating(1, 101, 4.0), _rating(1, 102, 3.0), _rating(1, 103, 5.0),
        _rating(2, 101, 3.0), _rating(2, 102, 2.0), _rating(2, 103, 4.0),
        _rating(2, 104, 3.0), _rating(2, 105, 4.0),
        _rating(3, 101, 5.0), _rating(3, 102, 4.0), _rating(3, 103, 5.0),
        _rating(3, 104, 5.0),
    ]
    user_stats = [_user_stat(1, 4.0), _user_stat(2, 3.2), _user_stat(3, 4.75)]
    item_stats = [_item_stat(i, 3.5, count=10) for i in [101, 102, 103, 104, 105, 201, 202, 203]]
    user_neighbors = [
        _user_neighbor(1, 2, 0.8, rank=1),
        _user_neighbor(1, 3, 0.6, rank=2),
    ]
    _seed(session, users, movies, ratings, user_stats, item_stats, user_neighbors)


class TestRecommendUserCF:

    def test_unknown_user_returns_popularity_fallback(self, session, patch_recs_db):
        """User not in user_stats → all results are popularity_fallback."""
        _seed(session, [_movie(101)], [_item_stat(101, mean=3.0, count=10)])
        result = recommend_user_cf(999, limit=1)
        assert len(result) == 1
        assert result[0]["reason"] == "popularity_fallback"

    def test_user_with_no_neighbors_returns_popularity_fallback(self, session, patch_recs_db):
        """Known user with no rows in user_neighbors → popularity fallback."""
        _seed(session, [_user(1), _movie(101), _movie(102)],
              [_rating(1, 101, 4.0)],
              [_user_stat(1, 4.0)],
              [_item_stat(101, mean=4.0, count=5), _item_stat(102, mean=3.0, count=3)])
        result = recommend_user_cf(1, limit=2)
        assert all(r["reason"] == "popularity_fallback" for r in result)

    def test_seen_movies_absent_from_results(self, session, patch_recs_db):
        """Movies already rated by user 1 must never appear in results."""
        _seed_user_cf_scenario(session)
        result = recommend_user_cf(1, limit=10)
        seen = {101, 102, 103}
        result_ids = {r["movie_id"] for r in result}
        assert result_ids.isdisjoint(seen)

    def test_correct_ranking_movie_105_first(self, session, patch_recs_db):
        """
        Movie 105 has score ≈ 4.8, movie 104 ≈ 3.993 → 105 must rank first.
        """
        _seed_user_cf_scenario(session)
        result = recommend_user_cf(1, limit=2)
        cf_results = [r for r in result if r["reason"] == "user_cf"]
        assert cf_results[0]["movie_id"] == 105

    def test_cf_scores_within_rating_range(self, session, patch_recs_db):
        """All CF scores must lie in [RATING_MIN, RATING_MAX]."""
        _seed_user_cf_scenario(session)
        result = recommend_user_cf(1, limit=10)
        for r in result:
            assert RATING_MIN <= r["score"] <= RATING_MAX

    def test_result_count_equals_limit(self, session, patch_recs_db):
        """Result list must contain exactly `limit` items (CF + fallback pad)."""
        _seed_user_cf_scenario(session)
        result = recommend_user_cf(1, limit=5)
        assert len(result) == 5

    def test_fallback_pads_when_cf_insufficient(self, session, patch_recs_db):
        """If fewer than `limit` CF results exist, the remainder uses popularity_fallback."""
        _seed_user_cf_scenario(session)
        # 2 CF candidates exist (104, 105); requesting 5 → 3 should be fallback
        result = recommend_user_cf(1, limit=5)
        reasons = [r["reason"] for r in result]
        assert "user_cf" in reasons
        assert "popularity_fallback" in reasons

    def test_fallback_does_not_duplicate_cf_movies(self, session, patch_recs_db):
        """Fallback must not return movies already included in CF results."""
        _seed_user_cf_scenario(session)
        result = recommend_user_cf(1, limit=5)
        movie_ids = [r["movie_id"] for r in result]
        assert len(movie_ids) == len(set(movie_ids))

    def test_result_has_required_keys(self, session, patch_recs_db):
        _seed_user_cf_scenario(session)
        result = recommend_user_cf(1, limit=1)
        assert set(result[0].keys()) == {"movie_id", "score", "reason"}

    def test_score_formula_movie_105(self, session, patch_recs_db):
        """
        Movie 105: only neighbor 2 (sim=0.8) rated it at 3.2+0.8=4.0... wait:
          neighbor 2 rated 105 at raw=4.0, mu_v=3.2 → centered=0.8
          score = mu_u + 0.8*0.8 / 0.8 = 4.0 + 0.8 = 4.8
        """
        _seed_user_cf_scenario(session)
        result = recommend_user_cf(1, limit=2)
        cf = {r["movie_id"]: r["score"] for r in result if r["reason"] == "user_cf"}
        assert cf[105] == pytest.approx(4.8, abs=1e-6)

    def test_score_formula_movie_104(self, session, patch_recs_db):
        """
        Movie 104: neighbor 2 (sim=0.8, centered=3.0-3.2=-0.2)
                   neighbor 3 (sim=0.6, centered=5.0-4.75=0.25)
        score = 4.0 + (0.8*-0.2 + 0.6*0.25) / (0.8+0.6)
              = 4.0 + (-0.16 + 0.15) / 1.4
        """
        _seed_user_cf_scenario(session)
        result = recommend_user_cf(1, limit=2)
        cf = {r["movie_id"]: r["score"] for r in result if r["reason"] == "user_cf"}
        expected = 4.0 + (-0.16 + 0.15) / 1.4
        assert cf[104] == pytest.approx(expected, abs=1e-6)


# ─────────────────────────────────────────────────────────────────────────────
# 10. recommend_item_cf integration
# ─────────────────────────────────────────────────────────────────────────────

def _seed_item_cf_scenario(session):
    """
    Standard item-CF test scenario:
      User 1 rated: 101 (4.0), 102 (3.0), 103 (5.0);  mean=4.0
      Item neighbors: 101→[(104,0.7),(105,0.5)], 103→[(104,0.6)]
      Movies 201-203 exist only in item_stats — available as fallback candidates.

    Expected CF scores (before clamping):
      Movie 104: 4.0 + (0.7*(4.0-4.0) + 0.6*(5.0-4.0)) / (0.7+0.6)
               = 4.0 + 0.6/1.3 ≈ 4.462
      Movie 105: 4.0 + (0.5*(4.0-4.0)) / 0.5 = 4.0
    """
    users = [_user(1)]
    movies = [_movie(i) for i in [101, 102, 103, 104, 105, 201, 202, 203]]
    ratings = [_rating(1, 101, 4.0), _rating(1, 102, 3.0), _rating(1, 103, 5.0)]
    user_stats = [_user_stat(1, 4.0)]
    item_stats = [_item_stat(i, 3.5, count=10) for i in [101, 102, 103, 104, 105, 201, 202, 203]]
    item_neighbors = [
        _item_neighbor(101, 104, 0.7, rank=1),
        _item_neighbor(101, 105, 0.5, rank=2),
        _item_neighbor(103, 104, 0.6, rank=1),
    ]
    _seed(session, users, movies, ratings, user_stats, item_stats, item_neighbors)


class TestRecommendItemCF:

    def test_unknown_user_returns_popularity_fallback(self, session, patch_recs_db):
        _seed(session, [_movie(101)], [_item_stat(101, mean=3.0, count=10)])
        result = recommend_item_cf(999, limit=1)
        assert result[0]["reason"] == "popularity_fallback"

    def test_seen_movies_absent_from_results(self, session, patch_recs_db):
        _seed_item_cf_scenario(session)
        result = recommend_item_cf(1, limit=10)
        seen = {101, 102, 103}
        result_ids = {r["movie_id"] for r in result}
        assert result_ids.isdisjoint(seen)

    def test_correct_ranking_movie_104_first(self, session, patch_recs_db):
        """Movie 104 has score ≈ 4.462, movie 105 has score = 4.0 → 104 first."""
        _seed_item_cf_scenario(session)
        result = recommend_item_cf(1, limit=2)
        cf_results = [r for r in result if r["reason"] == "item_cf"]
        assert cf_results[0]["movie_id"] == 104

    def test_cf_scores_within_rating_range(self, session, patch_recs_db):
        _seed_item_cf_scenario(session)
        result = recommend_item_cf(1, limit=10)
        for r in result:
            assert RATING_MIN <= r["score"] <= RATING_MAX

    def test_result_count_equals_limit(self, session, patch_recs_db):
        _seed_item_cf_scenario(session)
        result = recommend_item_cf(1, limit=5)
        assert len(result) == 5

    def test_fallback_pads_when_cf_insufficient(self, session, patch_recs_db):
        """2 CF candidates, requesting 5 → 3 popularity_fallback entries."""
        _seed_item_cf_scenario(session)
        result = recommend_item_cf(1, limit=5)
        reasons = [r["reason"] for r in result]
        assert "item_cf" in reasons
        assert "popularity_fallback" in reasons

    def test_fallback_does_not_duplicate_cf_movies(self, session, patch_recs_db):
        _seed_item_cf_scenario(session)
        result = recommend_item_cf(1, limit=5)
        movie_ids = [r["movie_id"] for r in result]
        assert len(movie_ids) == len(set(movie_ids))

    def test_result_has_required_keys(self, session, patch_recs_db):
        _seed_item_cf_scenario(session)
        result = recommend_item_cf(1, limit=1)
        assert set(result[0].keys()) == {"movie_id", "score", "reason"}

    def test_score_formula_movie_104(self, session, patch_recs_db):
        """
        Movie 104 contributions:
          from item 101: sim=0.7, centered = 4.0-4.0 = 0.0
          from item 103: sim=0.6, centered = 5.0-4.0 = 1.0
        score = 4.0 + (0.7*0.0 + 0.6*1.0) / (0.7+0.6) = 4.0 + 0.6/1.3
        """
        _seed_item_cf_scenario(session)
        result = recommend_item_cf(1, limit=2)
        cf = {r["movie_id"]: r["score"] for r in result if r["reason"] == "item_cf"}
        expected = 4.0 + 0.6 / 1.3
        assert cf[104] == pytest.approx(expected, abs=1e-6)

    def test_score_formula_movie_105(self, session, patch_recs_db):
        """
        Movie 105 contribution:
          from item 101: sim=0.5, centered = 4.0-4.0 = 0.0
        score = 4.0 + 0.0/0.5 = 4.0
        """
        _seed_item_cf_scenario(session)
        result = recommend_item_cf(1, limit=2)
        cf = {r["movie_id"]: r["score"] for r in result if r["reason"] == "item_cf"}
        assert cf[105] == pytest.approx(4.0, abs=1e-6)

    def test_no_item_neighbors_returns_popularity_fallback(self, session, patch_recs_db):
        """
        User has ratings but none of their rated items have neighbors
        → all results are popularity_fallback.
        """
        _seed(session,
              [_user(1), _movie(101), _movie(102)],
              [_rating(1, 101, 4.0)],
              [_user_stat(1, 4.0)],
              [_item_stat(101, 4.0, count=10), _item_stat(102, 3.5, count=5)])
        result = recommend_item_cf(1, limit=2)
        assert all(r["reason"] == "popularity_fallback" for r in result)
