"""
Tests for utils/similarity.py

Strategy
--------
* sys.path is set by conftest.py (backend/app is importable).
* A session-scoped in-memory SQLite engine is created here (DDL runs once).
* StaticPool is used so every session created from the engine shares the exact
  same physical connection — essential for in-memory SQLite.
* `clear_tables` (autouse) deletes all rows after every test so each test
  starts clean.
* `patch_similarity_db` patches the name that similarity.py bound directly
  from `db` at import time (from db import replace_all).
* Pure DataFrame tests (generate_user_pair_stats, compute_similarity, etc.)
  never touch the database — they request no DB fixtures.

Run from the backend/ directory:
    pytest tests/test_similarity.py -v
"""

import pytest
import numpy as np
import pandas as pd
from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import data.models as models
from data.models import Base, User, UserNeighbor, Movie, ItemNeighbor
import utils.similarity as sim
from utils.similarity import (
    generate_user_pair_stats,
    compute_similarity,
    build_top_k_neighbors,
    save_user_neighbors,
    recompute_user_neighbors,
    MIN_OVERLAP_USERS,
    ALPHA_USER,
    K_USER,
    MIN_SIMILARITY,
    generate_item_pair_stats,
    compute_item_similarity,
    build_top_k_item_neighbors,
    save_item_neighbors,
    recompute_item_neighbors,
    MIN_OVERLAP_ITEMS,
    ALPHA_ITEM,
    K_ITEM,
)


# ─────────────────────────────────────────────────────────────────────────────
# Engine / session / cleanup fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def test_engine():
    """
    Single in-memory SQLite engine for the whole test session.
    StaticPool ensures all sessions share the same physical connection.
    FK enforcement is enabled to mirror production.
    """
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
    """Live SQLAlchemy session for seeding data and querying results."""
    TestSession = sessionmaker(bind=test_engine)
    s = TestSession()
    yield s
    s.close()


@pytest.fixture(autouse=True)
def clear_tables(test_engine):
    """
    After every test, wipe every table so the next test starts clean.
    FK checks are disabled during the wipe so order doesn't matter.
    """
    yield
    with test_engine.connect() as conn:
        conn.execute(text("PRAGMA foreign_keys=OFF"))
        for table in reversed(Base.metadata.sorted_tables):
            conn.execute(table.delete())
        conn.execute(text("PRAGMA foreign_keys=ON"))
        conn.commit()


@pytest.fixture
def patch_similarity_db(monkeypatch, test_engine):
    """
    Patches the name that similarity.py imported directly from db:
        from db import replace_all
    Without this, patching the db module itself has no effect.
    """
    TestSession = sessionmaker(bind=test_engine)

    def _replace_all(delete_models, insert_objs):
        db = TestSession()
        for model in delete_models:
            db.query(model).delete()
        db.add_all(insert_objs)
        db.commit()
        db.close()

    monkeypatch.setattr(sim, "replace_all", _replace_all)


# ─────────────────────────────────────────────────────────────────────────────
# Small helper constructors
# ─────────────────────────────────────────────────────────────────────────────

def _user(uid):
    return User(user_id=uid)

def _neighbor(uid, nid, similarity, overlap_count, rank):
    return UserNeighbor(
        user_id=uid,
        neighbor_user_id=nid,
        similarity=similarity,
        overlap_count=overlap_count,
        rank=rank,
    )

def _seed(session, users=(), neighbors=()):
    """Insert users → neighbors in FK-safe order and commit."""
    for obj in list(users) + list(neighbors):
        session.add(obj)
    session.commit()

def _ratings_df(*rows):
    """
    Build a centered-ratings DataFrame.
    Each row: (user_id, movie_id, centered_rating)
    """
    return pd.DataFrame(
        [{"user_id": uid, "movie_id": mid, "centered_rating": cr} for uid, mid, cr in rows]
    )

def _pair_stats_df(user_id_x, user_id_y, overlap_count, numerator, denom_x, denom_y):
    """Build a single-row pair stats DataFrame."""
    return pd.DataFrame([{
        "user_id_x": user_id_x,
        "user_id_y": user_id_y,
        "overlap_count": overlap_count,
        "numerator": numerator,
        "denom_x": denom_x,
        "denom_y": denom_y,
    }])

def _sim_df(*rows):
    """Each row: (user_id_x, user_id_y, similarity, overlap_count)."""
    return pd.DataFrame(
        [{"user_id_x": ux, "user_id_y": uy, "similarity": s, "overlap_count": oc}
         for ux, uy, s, oc in rows]
    )

def _neighbors_df(*rows):
    """Each row: (user_id, neighbor_user_id, similarity, overlap_count, rank)."""
    return pd.DataFrame(
        [{"user_id": uid, "neighbor_user_id": nid, "similarity": s,
          "overlap_count": oc, "rank": r}
         for uid, nid, s, oc, r in rows]
    )


# ─────────────────────────────────────────────────────────────────────────────
# 1. Constants
# ─────────────────────────────────────────────────────────────────────────────

class TestConstants:
    def test_min_overlap_positive(self):
        assert MIN_OVERLAP_USERS > 0

    def test_alpha_positive(self):
        assert ALPHA_USER > 0

    def test_k_user_positive(self):
        assert K_USER > 0

    def test_min_similarity_non_negative(self):
        assert MIN_SIMILARITY >= 0.0


# ─────────────────────────────────────────────────────────────────────────────
# 2. generate_user_pair_stats
# ─────────────────────────────────────────────────────────────────────────────

class TestCandidateGeneration:

    def test_no_self_pairs(self):
        df = _ratings_df((1, 101, 1.0), (1, 102, 2.0), (2, 101, 1.0))
        result = generate_user_pair_stats(df)
        assert (result["user_id_x"] != result["user_id_y"]).all()

    def test_no_mirrored_duplicates(self):
        """Each undirected pair appears exactly once (user_id_x < user_id_y)."""
        df = _ratings_df((1, 101, 1.0), (2, 101, 1.0))
        result = generate_user_pair_stats(df)
        assert len(result) == 1
        assert result.iloc[0]["user_id_x"] < result.iloc[0]["user_id_y"]

    def test_correct_overlap_count_one_shared(self):
        df = _ratings_df((1, 101, 1.0), (2, 101, 2.0))
        result = generate_user_pair_stats(df)
        assert result.iloc[0]["overlap_count"] == 1

    def test_correct_overlap_count_two_shared(self):
        df = _ratings_df(
            (1, 101, 1.0), (1, 102, 2.0),
            (2, 101, 1.0), (2, 102, 3.0),
        )
        result = generate_user_pair_stats(df)
        assert result.iloc[0]["overlap_count"] == 2

    def test_no_shared_movies_empty_result(self):
        """Users rating completely disjoint movies → no pairs."""
        df = _ratings_df((1, 101, 1.0), (2, 102, 1.0))
        result = generate_user_pair_stats(df)
        assert result.empty

    def test_three_users_one_shared_movie_three_pairs(self):
        """3 users all rating movie 101 → C(3,2)=3 pairs."""
        df = _ratings_df((1, 101, 1.0), (2, 101, 2.0), (3, 101, 3.0))
        result = generate_user_pair_stats(df)
        assert len(result) == 3

    def test_numerator_computed_correctly(self):
        """2 shared movies: numerator = (1*2) + (3*4) = 14."""
        df = _ratings_df(
            (1, 101, 1.0), (1, 102, 3.0),
            (2, 101, 2.0), (2, 102, 4.0),
        )
        result = generate_user_pair_stats(df)
        assert result.iloc[0]["numerator"] == pytest.approx(14.0)

    def test_denom_x_computed_correctly(self):
        """denom_x = sum of centered_rating_x^2 = 1^2 + 3^2 = 10."""
        df = _ratings_df(
            (1, 101, 1.0), (1, 102, 3.0),
            (2, 101, 2.0), (2, 102, 4.0),
        )
        result = generate_user_pair_stats(df)
        assert result.iloc[0]["denom_x"] == pytest.approx(10.0)

    def test_denom_y_computed_correctly(self):
        """denom_y = sum of centered_rating_y^2 = 2^2 + 4^2 = 20."""
        df = _ratings_df(
            (1, 101, 1.0), (1, 102, 3.0),
            (2, 101, 2.0), (2, 102, 4.0),
        )
        result = generate_user_pair_stats(df)
        assert result.iloc[0]["denom_y"] == pytest.approx(20.0)

    def test_output_columns_present(self):
        df = _ratings_df((1, 101, 1.0), (2, 101, 1.0))
        result = generate_user_pair_stats(df)
        expected = {"user_id_x", "user_id_y", "overlap_count", "numerator", "denom_x", "denom_y"}
        assert expected.issubset(result.columns)

    def test_partial_overlap_two_users(self):
        """Users sharing only 1 of 2 possible movies → overlap=1."""
        df = _ratings_df(
            (1, 101, 1.0), (1, 102, 2.0),
            (2, 101, 1.5),               # user 2 only rated movie 101
        )
        result = generate_user_pair_stats(df)
        assert result.iloc[0]["overlap_count"] == 1


# ─────────────────────────────────────────────────────────────────────────────
# 3. compute_similarity
# ─────────────────────────────────────────────────────────────────────────────

class TestSimilarityMath:

    def test_perfect_positive_correlation_shrunk(self):
        """
        Identical centered ratings → raw_sim=1.0.
        With overlap=3, alpha=10: shrink = 3/13; similarity ≈ 3/13.
        """
        # numerator = 1*1 + 2*2 + 3*3 = 14; denom_x = denom_y = 14
        stats = _pair_stats_df(1, 2, 3, 14.0, 14.0, 14.0)
        result = compute_similarity(stats, min_overlap_users=3, alpha_user=10.0, min_similarity=-1.0)
        assert len(result) == 1
        expected = 1.0 * (3 / (3 + 10.0))
        assert result.iloc[0]["similarity"] == pytest.approx(expected, abs=1e-9)

    def test_shrink_increases_with_more_overlap(self):
        """More co-rated movies → shrink factor closer to 1 → higher similarity."""
        stats3  = _pair_stats_df(1, 2, 3,  1.0, 1.0, 1.0)
        stats10 = _pair_stats_df(1, 2, 10, 1.0, 1.0, 1.0)
        r3  = compute_similarity(stats3,  min_overlap_users=1, alpha_user=10.0, min_similarity=-1.0)
        r10 = compute_similarity(stats10, min_overlap_users=1, alpha_user=10.0, min_similarity=-1.0)
        assert r3.iloc[0]["similarity"] < r10.iloc[0]["similarity"]

    def test_zero_denominator_pair_dropped(self):
        """All centered ratings zero → denom=0 → pair must be dropped."""
        stats = _pair_stats_df(1, 2, 5, 0.0, 0.0, 0.0)
        result = compute_similarity(stats, min_overlap_users=1, min_similarity=-1.0)
        assert result.empty

    def test_overlap_filter_removes_low_count(self):
        stats = _pair_stats_df(1, 2, 2, 1.0, 1.0, 1.0)
        result = compute_similarity(stats, min_overlap_users=3)
        assert result.empty

    def test_overlap_filter_keeps_sufficient_count(self):
        stats = _pair_stats_df(1, 2, 3, 1.0, 1.0, 1.0)
        result = compute_similarity(stats, min_overlap_users=3, min_similarity=-1.0)
        assert len(result) == 1

    def test_similarity_clipped_at_positive_one(self):
        """Numerically inflated numerator is clipped to 1.0."""
        stats = _pair_stats_df(1, 2, 10, 100.0, 1.0, 1.0)
        result = compute_similarity(stats, min_overlap_users=1, min_similarity=-1.0)
        assert result.iloc[0]["similarity"] <= 1.0

    def test_similarity_clipped_at_negative_one(self):
        """Numerically deflated numerator is clipped to -1.0."""
        stats = _pair_stats_df(1, 2, 10, -100.0, 1.0, 1.0)
        result = compute_similarity(stats, min_overlap_users=1, min_similarity=-2.0)
        assert result.iloc[0]["similarity"] >= -1.0

    def test_min_similarity_drops_negative(self):
        """Default min_similarity=0.0 removes negative similarity pairs."""
        stats = _pair_stats_df(1, 2, 10, -1.0, 1.0, 1.0)
        result = compute_similarity(stats, min_overlap_users=1, min_similarity=0.0)
        assert result.empty

    def test_output_no_null_similarities(self):
        stats = _pair_stats_df(1, 2, 5, 3.0, 9.0, 4.0)
        result = compute_similarity(stats, min_overlap_users=1, min_similarity=-1.0)
        assert result["similarity"].notna().all()

    def test_output_columns_present(self):
        stats = _pair_stats_df(1, 2, 5, 1.0, 1.0, 1.0)
        result = compute_similarity(stats, min_overlap_users=1, min_similarity=-1.0)
        assert {"user_id_x", "user_id_y", "similarity", "overlap_count"}.issubset(result.columns)

    def test_overlap_count_preserved_in_output(self):
        stats = _pair_stats_df(1, 2, 7, 1.0, 1.0, 1.0)
        result = compute_similarity(stats, min_overlap_users=1, min_similarity=-1.0)
        assert result.iloc[0]["overlap_count"] == 7

    def test_multiple_pairs_filtered_correctly(self):
        """Three pairs: only those with overlap >= 3 and similarity > 0 survive."""
        stats = pd.concat([
            _pair_stats_df(1, 2, 5, 1.0, 1.0, 1.0),   # kept
            _pair_stats_df(1, 3, 2, 1.0, 1.0, 1.0),   # dropped (overlap < 3)
            _pair_stats_df(2, 3, 4, -1.0, 1.0, 1.0),  # dropped (negative sim)
        ], ignore_index=True)
        result = compute_similarity(stats, min_overlap_users=3, min_similarity=0.0)
        assert len(result) == 1
        assert result.iloc[0]["user_id_x"] == 1
        assert result.iloc[0]["user_id_y"] == 2


# ─────────────────────────────────────────────────────────────────────────────
# 4. build_top_k_neighbors
# ─────────────────────────────────────────────────────────────────────────────

class TestTopKBehavior:

    def test_rank_starts_at_one(self):
        df = _sim_df((1, 2, 0.9, 5))
        result = build_top_k_neighbors(df, k_user=10)
        assert result["rank"].min() == 1

    def test_max_rank_at_most_k(self):
        """5 neighbors but k=3 → max rank must not exceed 3."""
        pairs = [(1, i + 2, 0.5 - i * 0.05, 5) for i in range(5)]
        df = _sim_df(*pairs)
        result = build_top_k_neighbors(df, k_user=3)
        user1 = result[result["user_id"] == 1]
        assert user1["rank"].max() <= 3

    def test_directed_expansion_from_one_pair(self):
        """A single undirected pair (1,2) expands to directed rows for both users."""
        df = _sim_df((1, 2, 0.8, 5))
        result = build_top_k_neighbors(df, k_user=10)
        assert set(result["user_id"].unique()) == {1, 2}

    def test_sorted_by_similarity_desc_within_user(self):
        """For a given user higher similarity → lower rank number."""
        df = _sim_df((1, 2, 0.9, 5), (1, 3, 0.5, 5))
        result = build_top_k_neighbors(df, k_user=10)
        user1 = result[result["user_id"] == 1].sort_values("rank")
        sims = user1["similarity"].tolist()
        assert sims == sorted(sims, reverse=True)

    def test_k_limit_applied_per_user(self):
        """With 10 candidate neighbors and k=5, each user gets at most 5."""
        pairs = [(1, i + 2, 0.9, 5) for i in range(10)]
        df = _sim_df(*pairs)
        result = build_top_k_neighbors(df, k_user=5)
        user1 = result[result["user_id"] == 1]
        assert len(user1) <= 5

    def test_rank_contiguous_no_gaps(self):
        """Ranks per user must be 1, 2, ..., N without gaps."""
        pairs = [(1, i + 2, 0.9 - i * 0.1, 5) for i in range(4)]
        df = _sim_df(*pairs)
        result = build_top_k_neighbors(df, k_user=10)
        user1 = result[result["user_id"] == 1].sort_values("rank")
        assert list(user1["rank"]) == list(range(1, len(user1) + 1))

    def test_output_columns_present(self):
        df = _sim_df((1, 2, 0.8, 5))
        result = build_top_k_neighbors(df, k_user=10)
        expected = {"user_id", "neighbor_user_id", "similarity", "overlap_count", "rank"}
        assert expected.issubset(result.columns)

    def test_tiebreak_by_overlap_desc(self):
        """Equal similarity → higher overlap_count gets rank 1."""
        df = _sim_df((1, 2, 0.8, 10), (1, 3, 0.8, 5))
        result = build_top_k_neighbors(df, k_user=10)
        user1 = result[result["user_id"] == 1].sort_values("rank")
        assert user1.iloc[0]["overlap_count"] >= user1.iloc[1]["overlap_count"]

    def test_neighbor_ids_are_different_from_user_id(self):
        """No user should appear as their own neighbor."""
        df = _sim_df((1, 2, 0.8, 5), (2, 3, 0.7, 4))
        result = build_top_k_neighbors(df, k_user=10)
        assert (result["user_id"] != result["neighbor_user_id"]).all()

    def test_empty_sim_df_returns_empty(self):
        df = pd.DataFrame(columns=["user_id_x", "user_id_y", "similarity", "overlap_count"])
        result = build_top_k_neighbors(df, k_user=10)
        assert result.empty


# ─────────────────────────────────────────────────────────────────────────────
# 5. Persistence — save_user_neighbors
# ─────────────────────────────────────────────────────────────────────────────

class TestPersistence:

    def test_save_inserts_rows(self, session, patch_similarity_db):
        _seed(session, [_user(1), _user(2)])
        save_user_neighbors(_neighbors_df((1, 2, 0.8, 5, 1)))
        session.expire_all()
        assert session.query(UserNeighbor).count() == 1

    def test_replace_all_replaces_existing_rows(self, session, patch_similarity_db):
        """A second save_user_neighbors call fully replaces the first batch."""
        _seed(session, [_user(1), _user(2), _user(3)])
        save_user_neighbors(_neighbors_df((1, 2, 0.8, 5, 1)))
        save_user_neighbors(_neighbors_df((1, 3, 0.7, 4, 1)))
        session.expire_all()
        rows = session.query(UserNeighbor).all()
        assert len(rows) == 1
        assert rows[0].neighbor_user_id == 3

    def test_saved_values_correct(self, session, patch_similarity_db):
        _seed(session, [_user(1), _user(2)])
        save_user_neighbors(_neighbors_df((1, 2, 0.75, 6, 1)))
        session.expire_all()
        row = session.query(UserNeighbor).first()
        assert row.user_id == 1
        assert row.neighbor_user_id == 2
        assert row.similarity == pytest.approx(0.75)
        assert row.overlap_count == 6
        assert row.rank == 1

    def test_replace_all_called_once(self, patch_similarity_db, monkeypatch):
        calls = []
        monkeypatch.setattr(sim, "replace_all", lambda dm, objs: calls.append((dm, objs)))
        save_user_neighbors(_neighbors_df((1, 2, 0.8, 5, 1)))
        assert len(calls) == 1

    def test_replace_all_receives_user_neighbor_model(self, patch_similarity_db, monkeypatch):
        calls = []
        monkeypatch.setattr(sim, "replace_all", lambda dm, objs: calls.append((dm, objs)))
        save_user_neighbors(_neighbors_df((1, 2, 0.8, 5, 1)))
        assert models.UserNeighbor in calls[0][0]

    def test_multiple_rows_all_persisted(self, session, patch_similarity_db):
        _seed(session, [_user(i) for i in [1, 2, 3]])
        df = _neighbors_df((1, 2, 0.9, 5, 1), (1, 3, 0.7, 4, 2), (2, 1, 0.9, 5, 1))
        save_user_neighbors(df)
        session.expire_all()
        assert session.query(UserNeighbor).count() == 3


# ─────────────────────────────────────────────────────────────────────────────
# 6. Integration — full DataFrame pipeline
# ─────────────────────────────────────────────────────────────────────────────

class TestIntegration:
    """
    Builds synthetic centered-ratings directly (bypasses preprocess / real DB)
    and drives the full pair-stats → similarity → top-k pipeline.
    """

    def _make_ratings_df(self):
        """
        4 users each rating the same 4 movies → every pair shares 4 movies
        (well above MIN_OVERLAP_USERS=3).

        Users 1, 2, 3 are positively correlated with each other.
        User 4 is anti-correlated with users 1-3.
        """
        return _ratings_df(
            (1, 101,  1.0), (1, 102,  2.0), (1, 103,  3.0), (1, 104,  0.5),
            (2, 101,  1.0), (2, 102,  2.0), (2, 103,  3.0), (2, 104,  0.5),
            (3, 101,  0.5), (3, 102,  1.0), (3, 103,  1.5), (3, 104,  0.25),
            (4, 101, -1.0), (4, 102, -2.0), (4, 103, -3.0), (4, 104, -0.5),
        )

    def test_all_output_similarities_bounded(self):
        pair_stats = generate_user_pair_stats(self._make_ratings_df())
        sim_df = compute_similarity(pair_stats, min_overlap_users=3, min_similarity=-1.0)
        assert (sim_df["similarity"] >= -1.0).all()
        assert (sim_df["similarity"] <= 1.0).all()

    def test_all_output_similarities_finite(self):
        pair_stats = generate_user_pair_stats(self._make_ratings_df())
        sim_df = compute_similarity(pair_stats, min_overlap_users=3, min_similarity=-1.0)
        assert sim_df["similarity"].notna().all()

    def test_overlap_count_meets_minimum(self):
        pair_stats = generate_user_pair_stats(self._make_ratings_df())
        sim_df = compute_similarity(pair_stats, min_overlap_users=3, min_similarity=-1.0)
        assert (sim_df["overlap_count"] >= 3).all()

    def test_per_user_neighbor_count_at_most_k(self):
        pair_stats = generate_user_pair_stats(self._make_ratings_df())
        sim_df = compute_similarity(pair_stats, min_overlap_users=3, min_similarity=-1.0)
        neighbors = build_top_k_neighbors(sim_df, k_user=40)
        per_user_max_rank = neighbors.groupby("user_id")["rank"].max()
        assert (per_user_max_rank <= 40).all()

    def test_ranks_contiguous_per_user(self):
        pair_stats = generate_user_pair_stats(self._make_ratings_df())
        sim_df = compute_similarity(pair_stats, min_overlap_users=3, min_similarity=-1.0)
        neighbors = build_top_k_neighbors(sim_df, k_user=40)
        for _uid, group in neighbors.groupby("user_id"):
            ranks = sorted(group["rank"].tolist())
            assert ranks == list(range(1, len(ranks) + 1))

    def test_positive_only_filter_drops_anti_correlated(self):
        """With default min_similarity=0, user 4 (anti-correlated) gets 0 neighbors."""
        pair_stats = generate_user_pair_stats(self._make_ratings_df())
        sim_df = compute_similarity(pair_stats, min_overlap_users=3, min_similarity=0.0)
        neighbors = build_top_k_neighbors(sim_df, k_user=40)
        assert 4 not in neighbors["user_id"].values

    def test_recompute_replaces_stale_rows(self, session, patch_similarity_db, monkeypatch):
        """Calling recompute twice produces the same count, not doubled rows."""
        _seed(session, [_user(i) for i in [1, 2, 3, 4]])
        df = self._make_ratings_df()
        monkeypatch.setattr(sim, "preprocess", lambda: (df, {}, {}, 0.0))

        recompute_user_neighbors()
        count1 = session.query(UserNeighbor).count()

        recompute_user_neighbors()
        count2 = session.query(UserNeighbor).count()

        assert count1 > 0           # sanity: something was written
        assert count2 == count1     # second run replaces, not appends

    def test_recompute_returns_dataframe(self, session, patch_similarity_db, monkeypatch):
        _seed(session, [_user(i) for i in [1, 2, 3, 4]])
        df = self._make_ratings_df()
        monkeypatch.setattr(sim, "preprocess", lambda: (df, {}, {}, 0.0))
        result = recompute_user_neighbors()
        assert isinstance(result, pd.DataFrame)

    def test_recompute_output_has_required_columns(self, session, patch_similarity_db, monkeypatch):
        _seed(session, [_user(i) for i in [1, 2, 3, 4]])
        df = self._make_ratings_df()
        monkeypatch.setattr(sim, "preprocess", lambda: (df, {}, {}, 0.0))
        result = recompute_user_neighbors()
        expected = {"user_id", "neighbor_user_id", "similarity", "overlap_count", "rank"}
        assert expected.issubset(result.columns)


# ─────────────────────────────────────────────────────────────────────────────
# Item-item helpers
# ─────────────────────────────────────────────────────────────────────────────

def _movie(mid):
    return Movie(movie_id=mid, title=f"Movie {mid}")

def _item_neighbor(mid, nmid, similarity, overlap_count, rank):
    return ItemNeighbor(
        movie_id=mid,
        neighbor_movie_id=nmid,
        similarity=similarity,
        overlap_count=overlap_count,
        rank=rank,
    )

def _seed_items(session, movies=(), neighbors=()):
    """Insert movies → item_neighbors in FK-safe order and commit."""
    for obj in list(movies) + list(neighbors):
        session.add(obj)
    session.commit()

def _item_pair_stats_df(movie_id_x, movie_id_y, overlap_count, numerator, denom_x, denom_y):
    """Build a single-row item pair stats DataFrame."""
    return pd.DataFrame([{
        "movie_id_x": movie_id_x,
        "movie_id_y": movie_id_y,
        "overlap_count": overlap_count,
        "numerator": numerator,
        "denom_x": denom_x,
        "denom_y": denom_y,
    }])

def _item_sim_df(*rows):
    """Each row: (movie_id_x, movie_id_y, similarity, overlap_count)."""
    return pd.DataFrame(
        [{"movie_id_x": mx, "movie_id_y": my, "similarity": s, "overlap_count": oc}
         for mx, my, s, oc in rows]
    )

def _item_neighbors_df(*rows):
    """Each row: (movie_id, neighbor_movie_id, similarity, overlap_count, rank)."""
    return pd.DataFrame(
        [{"movie_id": mid, "neighbor_movie_id": nmid, "similarity": s,
          "overlap_count": oc, "rank": r}
         for mid, nmid, s, oc, r in rows]
    )


# ─────────────────────────────────────────────────────────────────────────────
# 7. Item constants
# ─────────────────────────────────────────────────────────────────────────────

class TestItemConstants:
    def test_min_overlap_items_positive(self):
        assert MIN_OVERLAP_ITEMS > 0

    def test_alpha_item_positive(self):
        assert ALPHA_ITEM > 0

    def test_k_item_positive(self):
        assert K_ITEM > 0


# ─────────────────────────────────────────────────────────────────────────────
# 8. generate_item_pair_stats
# ─────────────────────────────────────────────────────────────────────────────

class TestItemCandidateGeneration:

    def test_no_self_pairs(self):
        df = _ratings_df((1, 101, 1.0), (1, 102, 2.0), (2, 101, 1.0))
        result = generate_item_pair_stats(df)
        assert (result["movie_id_x"] != result["movie_id_y"]).all()

    def test_no_mirrored_duplicates(self):
        """Each undirected pair appears exactly once (movie_id_x < movie_id_y)."""
        df = _ratings_df((1, 101, 1.0), (1, 102, 2.0))
        result = generate_item_pair_stats(df)
        assert len(result) == 1
        assert result.iloc[0]["movie_id_x"] < result.iloc[0]["movie_id_y"]

    def test_correct_overlap_count_one_shared_user(self):
        """Movies 101 and 102 both rated by user 1 → overlap = 1."""
        df = _ratings_df((1, 101, 1.0), (1, 102, 2.0))
        result = generate_item_pair_stats(df)
        assert result.iloc[0]["overlap_count"] == 1

    def test_correct_overlap_count_two_shared_users(self):
        df = _ratings_df(
            (1, 101, 1.0), (1, 102, 2.0),
            (2, 101, 1.0), (2, 102, 3.0),
        )
        result = generate_item_pair_stats(df)
        assert result.iloc[0]["overlap_count"] == 2

    def test_no_shared_users_empty_result(self):
        """Movies rated by completely disjoint users → no pairs."""
        df = _ratings_df((1, 101, 1.0), (2, 102, 1.0))
        result = generate_item_pair_stats(df)
        assert result.empty

    def test_three_movies_one_shared_user_three_pairs(self):
        """1 user rating 3 movies → C(3,2)=3 pairs."""
        df = _ratings_df((1, 101, 1.0), (1, 102, 2.0), (1, 103, 3.0))
        result = generate_item_pair_stats(df)
        assert len(result) == 3

    def test_numerator_computed_correctly(self):
        """2 shared users: numerator = (1*2) + (3*4) = 14."""
        df = _ratings_df(
            (1, 101, 1.0), (1, 102, 2.0),
            (2, 101, 3.0), (2, 102, 4.0),
        )
        result = generate_item_pair_stats(df)
        assert result.iloc[0]["numerator"] == pytest.approx(14.0)

    def test_denom_x_computed_correctly(self):
        """denom_x = sum of centered_rating_x^2 over shared users = 1^2 + 3^2 = 10."""
        df = _ratings_df(
            (1, 101, 1.0), (1, 102, 2.0),
            (2, 101, 3.0), (2, 102, 4.0),
        )
        result = generate_item_pair_stats(df)
        assert result.iloc[0]["denom_x"] == pytest.approx(10.0)

    def test_denom_y_computed_correctly(self):
        """denom_y = sum of centered_rating_y^2 over shared users = 2^2 + 4^2 = 20."""
        df = _ratings_df(
            (1, 101, 1.0), (1, 102, 2.0),
            (2, 101, 3.0), (2, 102, 4.0),
        )
        result = generate_item_pair_stats(df)
        assert result.iloc[0]["denom_y"] == pytest.approx(20.0)

    def test_output_columns_present(self):
        df = _ratings_df((1, 101, 1.0), (1, 102, 1.0))
        result = generate_item_pair_stats(df)
        expected = {"movie_id_x", "movie_id_y", "overlap_count", "numerator", "denom_x", "denom_y"}
        assert expected.issubset(result.columns)

    def test_partial_overlap_two_movies(self):
        """Movie 101 and 102 share only 1 of 2 possible users → overlap=1."""
        df = _ratings_df(
            (1, 101, 1.0), (1, 102, 2.0),
            (2, 101, 1.5),               # user 2 only rated movie 101
        )
        result = generate_item_pair_stats(df)
        assert result.iloc[0]["overlap_count"] == 1


# ─────────────────────────────────────────────────────────────────────────────
# 9. compute_item_similarity
# ─────────────────────────────────────────────────────────────────────────────

class TestItemSimilarityMath:

    def test_perfect_positive_correlation_shrunk(self):
        """
        Identical centered ratings → raw_sim=1.0.
        With overlap=3, alpha=10: shrink = 3/13; similarity ≈ 3/13.
        """
        stats = _item_pair_stats_df(101, 102, 3, 14.0, 14.0, 14.0)
        result = compute_item_similarity(stats, min_overlap_items=3, alpha_item=10.0, min_similarity=-1.0)
        assert len(result) == 1
        expected = 1.0 * (3 / (3 + 10.0))
        assert result.iloc[0]["similarity"] == pytest.approx(expected, abs=1e-9)

    def test_shrink_increases_with_more_overlap(self):
        """More co-rated users → shrink factor closer to 1 → higher similarity."""
        stats3  = _item_pair_stats_df(101, 102, 3,  1.0, 1.0, 1.0)
        stats10 = _item_pair_stats_df(101, 102, 10, 1.0, 1.0, 1.0)
        r3  = compute_item_similarity(stats3,  min_overlap_items=1, alpha_item=10.0, min_similarity=-1.0)
        r10 = compute_item_similarity(stats10, min_overlap_items=1, alpha_item=10.0, min_similarity=-1.0)
        assert r3.iloc[0]["similarity"] < r10.iloc[0]["similarity"]

    def test_zero_denominator_pair_dropped(self):
        """All centered ratings zero → denom=0 → pair must be dropped."""
        stats = _item_pair_stats_df(101, 102, 5, 0.0, 0.0, 0.0)
        result = compute_item_similarity(stats, min_overlap_items=1, min_similarity=-1.0)
        assert result.empty

    def test_overlap_filter_removes_low_count(self):
        stats = _item_pair_stats_df(101, 102, 2, 1.0, 1.0, 1.0)
        result = compute_item_similarity(stats, min_overlap_items=3)
        assert result.empty

    def test_overlap_filter_keeps_sufficient_count(self):
        stats = _item_pair_stats_df(101, 102, 3, 1.0, 1.0, 1.0)
        result = compute_item_similarity(stats, min_overlap_items=3, min_similarity=-1.0)
        assert len(result) == 1

    def test_similarity_clipped_at_positive_one(self):
        stats = _item_pair_stats_df(101, 102, 10, 100.0, 1.0, 1.0)
        result = compute_item_similarity(stats, min_overlap_items=1, min_similarity=-1.0)
        assert result.iloc[0]["similarity"] <= 1.0

    def test_similarity_clipped_at_negative_one(self):
        stats = _item_pair_stats_df(101, 102, 10, -100.0, 1.0, 1.0)
        result = compute_item_similarity(stats, min_overlap_items=1, min_similarity=-2.0)
        assert result.iloc[0]["similarity"] >= -1.0

    def test_min_similarity_drops_negative(self):
        stats = _item_pair_stats_df(101, 102, 10, -1.0, 1.0, 1.0)
        result = compute_item_similarity(stats, min_overlap_items=1, min_similarity=0.0)
        assert result.empty

    def test_output_no_null_similarities(self):
        stats = _item_pair_stats_df(101, 102, 5, 3.0, 9.0, 4.0)
        result = compute_item_similarity(stats, min_overlap_items=1, min_similarity=-1.0)
        assert result["similarity"].notna().all()

    def test_output_columns_present(self):
        stats = _item_pair_stats_df(101, 102, 5, 1.0, 1.0, 1.0)
        result = compute_item_similarity(stats, min_overlap_items=1, min_similarity=-1.0)
        assert {"movie_id_x", "movie_id_y", "similarity", "overlap_count"}.issubset(result.columns)

    def test_overlap_count_preserved_in_output(self):
        stats = _item_pair_stats_df(101, 102, 7, 1.0, 1.0, 1.0)
        result = compute_item_similarity(stats, min_overlap_items=1, min_similarity=-1.0)
        assert result.iloc[0]["overlap_count"] == 7

    def test_multiple_pairs_filtered_correctly(self):
        """Three pairs: only those with overlap >= 3 and similarity > 0 survive."""
        stats = pd.concat([
            _item_pair_stats_df(101, 102, 5, 1.0, 1.0, 1.0),   # kept
            _item_pair_stats_df(101, 103, 2, 1.0, 1.0, 1.0),   # dropped (overlap < 3)
            _item_pair_stats_df(102, 103, 4, -1.0, 1.0, 1.0),  # dropped (negative sim)
        ], ignore_index=True)
        result = compute_item_similarity(stats, min_overlap_items=3, min_similarity=0.0)
        assert len(result) == 1
        assert result.iloc[0]["movie_id_x"] == 101
        assert result.iloc[0]["movie_id_y"] == 102


# ─────────────────────────────────────────────────────────────────────────────
# 10. build_top_k_item_neighbors
# ─────────────────────────────────────────────────────────────────────────────

class TestItemTopKBehavior:

    def test_rank_starts_at_one(self):
        df = _item_sim_df((101, 102, 0.9, 5))
        result = build_top_k_item_neighbors(df, k_item=10)
        assert result["rank"].min() == 1

    def test_max_rank_at_most_k(self):
        """5 neighbors but k=3 → max rank must not exceed 3."""
        pairs = [(101, 100 + i + 2, 0.5 - i * 0.05, 5) for i in range(5)]
        df = _item_sim_df(*pairs)
        result = build_top_k_item_neighbors(df, k_item=3)
        item101 = result[result["movie_id"] == 101]
        assert item101["rank"].max() <= 3

    def test_directed_expansion_from_one_pair(self):
        """A single undirected pair (101,102) expands to directed rows for both movies."""
        df = _item_sim_df((101, 102, 0.8, 5))
        result = build_top_k_item_neighbors(df, k_item=10)
        assert set(result["movie_id"].unique()) == {101, 102}

    def test_sorted_by_similarity_desc_within_item(self):
        """For a given movie higher similarity → lower rank number."""
        df = _item_sim_df((101, 102, 0.9, 5), (101, 103, 0.5, 5))
        result = build_top_k_item_neighbors(df, k_item=10)
        item101 = result[result["movie_id"] == 101].sort_values("rank")
        sims = item101["similarity"].tolist()
        assert sims == sorted(sims, reverse=True)

    def test_k_limit_applied_per_item(self):
        """With 10 candidate neighbors and k=5, each movie gets at most 5."""
        pairs = [(101, 100 + i + 2, 0.9, 5) for i in range(10)]
        df = _item_sim_df(*pairs)
        result = build_top_k_item_neighbors(df, k_item=5)
        item101 = result[result["movie_id"] == 101]
        assert len(item101) <= 5

    def test_rank_contiguous_no_gaps(self):
        """Ranks per movie must be 1, 2, ..., N without gaps."""
        pairs = [(101, 100 + i + 2, 0.9 - i * 0.1, 5) for i in range(4)]
        df = _item_sim_df(*pairs)
        result = build_top_k_item_neighbors(df, k_item=10)
        item101 = result[result["movie_id"] == 101].sort_values("rank")
        assert list(item101["rank"]) == list(range(1, len(item101) + 1))

    def test_output_columns_present(self):
        df = _item_sim_df((101, 102, 0.8, 5))
        result = build_top_k_item_neighbors(df, k_item=10)
        expected = {"movie_id", "neighbor_movie_id", "similarity", "overlap_count", "rank"}
        assert expected.issubset(result.columns)

    def test_tiebreak_by_overlap_desc(self):
        """Equal similarity → higher overlap_count gets rank 1."""
        df = _item_sim_df((101, 102, 0.8, 10), (101, 103, 0.8, 5))
        result = build_top_k_item_neighbors(df, k_item=10)
        item101 = result[result["movie_id"] == 101].sort_values("rank")
        assert item101.iloc[0]["overlap_count"] >= item101.iloc[1]["overlap_count"]

    def test_neighbor_ids_different_from_movie_id(self):
        """No movie should appear as its own neighbor."""
        df = _item_sim_df((101, 102, 0.8, 5), (102, 103, 0.7, 4))
        result = build_top_k_item_neighbors(df, k_item=10)
        assert (result["movie_id"] != result["neighbor_movie_id"]).all()

    def test_empty_sim_df_returns_empty(self):
        df = pd.DataFrame(columns=["movie_id_x", "movie_id_y", "similarity", "overlap_count"])
        result = build_top_k_item_neighbors(df, k_item=10)
        assert result.empty


# ─────────────────────────────────────────────────────────────────────────────
# 11. Persistence — save_item_neighbors
# ─────────────────────────────────────────────────────────────────────────────

class TestItemPersistence:

    def test_save_inserts_rows(self, session, patch_similarity_db):
        _seed_items(session, [_movie(101), _movie(102)])
        save_item_neighbors(_item_neighbors_df((101, 102, 0.8, 5, 1)))
        session.expire_all()
        assert session.query(ItemNeighbor).count() == 1

    def test_replace_all_replaces_existing_rows(self, session, patch_similarity_db):
        """A second save_item_neighbors call fully replaces the first batch."""
        _seed_items(session, [_movie(101), _movie(102), _movie(103)])
        save_item_neighbors(_item_neighbors_df((101, 102, 0.8, 5, 1)))
        save_item_neighbors(_item_neighbors_df((101, 103, 0.7, 4, 1)))
        session.expire_all()
        rows = session.query(ItemNeighbor).all()
        assert len(rows) == 1
        assert rows[0].neighbor_movie_id == 103

    def test_saved_values_correct(self, session, patch_similarity_db):
        _seed_items(session, [_movie(101), _movie(102)])
        save_item_neighbors(_item_neighbors_df((101, 102, 0.75, 6, 1)))
        session.expire_all()
        row = session.query(ItemNeighbor).first()
        assert row.movie_id == 101
        assert row.neighbor_movie_id == 102
        assert row.similarity == pytest.approx(0.75)
        assert row.overlap_count == 6
        assert row.rank == 1

    def test_replace_all_called_once(self, patch_similarity_db, monkeypatch):
        calls = []
        monkeypatch.setattr(sim, "replace_all", lambda dm, objs: calls.append((dm, objs)))
        save_item_neighbors(_item_neighbors_df((101, 102, 0.8, 5, 1)))
        assert len(calls) == 1

    def test_replace_all_receives_item_neighbor_model(self, patch_similarity_db, monkeypatch):
        calls = []
        monkeypatch.setattr(sim, "replace_all", lambda dm, objs: calls.append((dm, objs)))
        save_item_neighbors(_item_neighbors_df((101, 102, 0.8, 5, 1)))
        assert models.ItemNeighbor in calls[0][0]

    def test_multiple_rows_all_persisted(self, session, patch_similarity_db):
        _seed_items(session, [_movie(i) for i in [101, 102, 103]])
        df = _item_neighbors_df((101, 102, 0.9, 5, 1), (101, 103, 0.7, 4, 2), (102, 101, 0.9, 5, 1))
        save_item_neighbors(df)
        session.expire_all()
        assert session.query(ItemNeighbor).count() == 3


# ─────────────────────────────────────────────────────────────────────────────
# 12. Integration — full item DataFrame pipeline
# ─────────────────────────────────────────────────────────────────────────────

class TestItemIntegration:
    """
    Builds synthetic centered-ratings directly (bypasses preprocess / real DB)
    and drives the full item pair-stats → similarity → top-k pipeline.

    4 movies, each rated by 4 users → every item pair shares 4 users
    (well above MIN_OVERLAP_ITEMS=3).

    Movies 101, 102, 103 are positively correlated with each other.
    Movie 104 is anti-correlated with movies 101-103.
    """

    def _make_ratings_df(self):
        return _ratings_df(
            (1, 101,  1.0), (1, 102,  1.0), (1, 103,  0.5), (1, 104, -1.0),
            (2, 101,  2.0), (2, 102,  2.0), (2, 103,  1.0), (2, 104, -2.0),
            (3, 101,  3.0), (3, 102,  3.0), (3, 103,  1.5), (3, 104, -3.0),
            (4, 101,  0.5), (4, 102,  0.5), (4, 103,  0.25), (4, 104, -0.5),
        )

    def test_all_output_similarities_bounded(self):
        pair_stats = generate_item_pair_stats(self._make_ratings_df())
        sim_df = compute_item_similarity(pair_stats, min_overlap_items=3, min_similarity=-1.0)
        assert (sim_df["similarity"] >= -1.0).all()
        assert (sim_df["similarity"] <= 1.0).all()

    def test_all_output_similarities_finite(self):
        pair_stats = generate_item_pair_stats(self._make_ratings_df())
        sim_df = compute_item_similarity(pair_stats, min_overlap_items=3, min_similarity=-1.0)
        assert sim_df["similarity"].notna().all()

    def test_overlap_count_meets_minimum(self):
        pair_stats = generate_item_pair_stats(self._make_ratings_df())
        sim_df = compute_item_similarity(pair_stats, min_overlap_items=3, min_similarity=-1.0)
        assert (sim_df["overlap_count"] >= 3).all()

    def test_per_item_neighbor_count_at_most_k(self):
        pair_stats = generate_item_pair_stats(self._make_ratings_df())
        sim_df = compute_item_similarity(pair_stats, min_overlap_items=3, min_similarity=-1.0)
        neighbors = build_top_k_item_neighbors(sim_df, k_item=40)
        per_item_max_rank = neighbors.groupby("movie_id")["rank"].max()
        assert (per_item_max_rank <= 40).all()

    def test_ranks_contiguous_per_item(self):
        pair_stats = generate_item_pair_stats(self._make_ratings_df())
        sim_df = compute_item_similarity(pair_stats, min_overlap_items=3, min_similarity=-1.0)
        neighbors = build_top_k_item_neighbors(sim_df, k_item=40)
        for _mid, group in neighbors.groupby("movie_id"):
            ranks = sorted(group["rank"].tolist())
            assert ranks == list(range(1, len(ranks) + 1))

    def test_positive_only_filter_drops_anti_correlated(self):
        """With default min_similarity=0, movie 104 (anti-correlated) gets 0 neighbors."""
        pair_stats = generate_item_pair_stats(self._make_ratings_df())
        sim_df = compute_item_similarity(pair_stats, min_overlap_items=3, min_similarity=0.0)
        neighbors = build_top_k_item_neighbors(sim_df, k_item=40)
        assert 104 not in neighbors["movie_id"].values

    def test_recompute_replaces_stale_rows(self, session, patch_similarity_db, monkeypatch):
        """Calling recompute_item_neighbors twice produces the same count, not doubled rows."""
        _seed_items(session, [_movie(i) for i in [101, 102, 103, 104]])
        df = self._make_ratings_df()
        monkeypatch.setattr(sim, "preprocess", lambda: (df, {}, {}, 0.0))

        recompute_item_neighbors()
        count1 = session.query(ItemNeighbor).count()

        recompute_item_neighbors()
        count2 = session.query(ItemNeighbor).count()

        assert count1 > 0
        assert count2 == count1

    def test_recompute_returns_dataframe(self, session, patch_similarity_db, monkeypatch):
        _seed_items(session, [_movie(i) for i in [101, 102, 103, 104]])
        df = self._make_ratings_df()
        monkeypatch.setattr(sim, "preprocess", lambda: (df, {}, {}, 0.0))
        result = recompute_item_neighbors()
        assert isinstance(result, pd.DataFrame)

    def test_recompute_output_has_required_columns(self, session, patch_similarity_db, monkeypatch):
        _seed_items(session, [_movie(i) for i in [101, 102, 103, 104]])
        df = self._make_ratings_df()
        monkeypatch.setattr(sim, "preprocess", lambda: (df, {}, {}, 0.0))
        result = recompute_item_neighbors()
        expected = {"movie_id", "neighbor_movie_id", "similarity", "overlap_count", "rank"}
        assert expected.issubset(result.columns)
