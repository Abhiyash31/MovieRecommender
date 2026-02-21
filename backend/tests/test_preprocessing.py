"""
Tests for utils/preprocessing.py

Strategy
--------
* sys.path is set by conftest.py (backend/app is importable).
* A session-scoped in-memory SQLite engine is created here (DDL runs once).
* StaticPool is used so every session created from the engine shares the exact
  same physical connection — essential for in-memory SQLite where each new
  connection gets its own empty database.
* `clear_tables` (autouse) deletes all rows after every test so each test
  starts clean.  Because it's defined at module-level it only applies to tests
  in this file.
* `patch_preprocessing_db` patches the names that preprocessing.py bound
  directly from `db` at import time (from db import get_db, replace_all).
  Without this, patching the db module itself has no effect.
* Pure DataFrame tests (deduplicate, filter_rating_range, etc.) never touch
  the database — they request no DB fixtures.

Run from the backend/ directory:
    pytest tests/test_preprocessing.py -v
"""

from datetime import datetime, timezone

import pytest
import pandas as pd
from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import data.models as models
from data.models import Base, User, Movie, Rating, UserStat, ItemStat
import utils.preprocessing as pp
from utils.preprocessing import (
    load_ratings,
    deduplicate,
    filter_rating_range,
    apply_support_filters,
    compute_stats,
    save_stats,
    build_center_ratings,
    build_lookup_dicts,
    preprocess,
    MIN_USER_RATINGS,
    MIN_ITEM_RATINGS,
    RATING_MIN,
    RATING_MAX,
)


# ─────────────────────────────────────────────────────────────────────────────
# Shared timestamps used across many tests
# ─────────────────────────────────────────────────────────────────────────────

_T0 = datetime(2020, 1, 1, tzinfo=timezone.utc)
_T1 = datetime(2020, 1, 2, tzinfo=timezone.utc)
_T2 = datetime(2020, 1, 3, tzinfo=timezone.utc)


# ─────────────────────────────────────────────────────────────────────────────
# Engine / session / cleanup fixtures (module-local so they don't clash with
# the fixtures defined inside test_data_ingestion.py)
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def test_engine():
    """
    Single in-memory SQLite engine for the whole test session.
    StaticPool ensures all sessions share the same physical connection so
    committed writes from one session are immediately visible to another.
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
    (autouse at module scope → applies only to tests in this file.)
    """
    yield
    with test_engine.connect() as conn:
        conn.execute(text("PRAGMA foreign_keys=OFF"))
        for table in reversed(Base.metadata.sorted_tables):
            conn.execute(table.delete())
        conn.execute(text("PRAGMA foreign_keys=ON"))
        conn.commit()


@pytest.fixture
def patch_preprocessing_db(monkeypatch, test_engine):
    """
    Patches the two names that preprocessing.py imported directly from db:
        from db import get_db, replace_all
    Without this, patching the db module itself has no effect on preprocessing's
    local references (Python binds names at import time).
    """
    TestSession = sessionmaker(bind=test_engine)

    def _get_db():
        return TestSession()

    def _replace_all(delete_models, insert_objs):
        db = TestSession()
        for model in delete_models:
            db.query(model).delete()
        db.add_all(insert_objs)
        db.commit()
        db.close()

    monkeypatch.setattr(pp, "get_db", _get_db)
    monkeypatch.setattr(pp, "replace_all", _replace_all)


# ─────────────────────────────────────────────────────────────────────────────
# Small helper constructors
# ─────────────────────────────────────────────────────────────────────────────

def _user(uid):
    return User(user_id=uid)

def _movie(mid, title="Test Movie", year=2000):
    return Movie(movie_id=mid, title=title, release_year=year)

def _rating(uid, mid, rating, rated_at=_T0):
    return Rating(user_id=uid, movie_id=mid, rating=rating, rated_at=rated_at)

def _seed(session, users=(), movies=(), ratings=()):
    """Insert users → movies → ratings in FK-safe order and commit."""
    for obj in list(users) + list(movies) + list(ratings):
        session.add(obj)
    session.commit()

def _rdf(*rows):
    """
    Build a ratings DataFrame.
    Each row: (user_id, movie_id, rating)  →  rated_at defaults to _T0
              (user_id, movie_id, rating, rated_at)
    """
    records = []
    for row in rows:
        if len(row) == 3:
            uid, mid, r = row
            records.append({"user_id": uid, "movie_id": mid, "rating": r, "rated_at": _T0})
        else:
            uid, mid, r, ts = row
            records.append({"user_id": uid, "movie_id": mid, "rating": r, "rated_at": ts})
    return pd.DataFrame(records)

def _user_stats(*rows):
    """(user_id, rating_count, mean_rating, std_rating) → DataFrame."""
    return pd.DataFrame(rows, columns=["user_id", "rating_count", "mean_rating", "std_rating"])

def _item_stats(*rows):
    """(movie_id, rating_count, mean_rating, std_rating) → DataFrame."""
    return pd.DataFrame(rows, columns=["movie_id", "rating_count", "mean_rating", "std_rating"])


# ─────────────────────────────────────────────────────────────────────────────
# 1. Constants
# ─────────────────────────────────────────────────────────────────────────────

class TestConstants:
    def test_rating_min_is_0_5(self):
        assert RATING_MIN == 0.5

    def test_rating_max_is_5_0(self):
        assert RATING_MAX == 5.0

    def test_min_user_ratings_positive(self):
        assert MIN_USER_RATINGS > 0

    def test_min_item_ratings_positive(self):
        assert MIN_ITEM_RATINGS > 0

    def test_default_user_and_item_thresholds_match(self):
        assert MIN_USER_RATINGS == MIN_ITEM_RATINGS


# ─────────────────────────────────────────────────────────────────────────────
# 2. load_ratings
# ─────────────────────────────────────────────────────────────────────────────

class TestLoadRatings:
    """load_ratings queries the DB and returns a DataFrame."""

    def test_empty_db_returns_empty_dataframe(self, session, patch_preprocessing_db):
        result = load_ratings()
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_returns_correct_columns(self, session, patch_preprocessing_db):
        _seed(session, [_user(1)], [_movie(101)], [_rating(1, 101, 3.0)])
        result = load_ratings()
        assert set(result.columns) == {"user_id", "movie_id", "rating", "rated_at"}

    def test_single_rating_one_row(self, session, patch_preprocessing_db):
        _seed(session, [_user(1)], [_movie(101)], [_rating(1, 101, 4.0)])
        assert len(load_ratings()) == 1

    def test_multiple_ratings_correct_count(self, session, patch_preprocessing_db):
        _seed(
            session,
            [_user(1), _user(2)],
            [_movie(101), _movie(102)],
            [_rating(1, 101, 3.0), _rating(1, 102, 4.0), _rating(2, 101, 2.5)],
        )
        assert len(load_ratings()) == 3

    def test_values_match_inserted_data(self, session, patch_preprocessing_db):
        ts = datetime(2021, 6, 15, 12, 0, 0, tzinfo=timezone.utc)
        _seed(session, [_user(42)], [_movie(999)], [_rating(42, 999, 4.5, ts)])
        row = load_ratings().iloc[0]
        assert row["user_id"] == 42
        assert row["movie_id"] == 999
        assert row["rating"] == pytest.approx(4.5)
        # SQLite stores datetimes without timezone; compare the naive value
        rated_at = row["rated_at"]
        if hasattr(rated_at, "to_pydatetime"):
            rated_at = rated_at.to_pydatetime()
        assert rated_at.replace(tzinfo=None) == ts.replace(tzinfo=None)

    def test_user_id_is_numeric(self, session, patch_preprocessing_db):
        _seed(session, [_user(1)], [_movie(101)], [_rating(1, 101, 3.0)])
        assert pd.api.types.is_numeric_dtype(load_ratings()["user_id"])

    def test_rating_column_is_numeric(self, session, patch_preprocessing_db):
        _seed(session, [_user(1)], [_movie(101)], [_rating(1, 101, 3.0)])
        assert pd.api.types.is_numeric_dtype(load_ratings()["rating"])

    def test_all_rows_have_non_null_rating(self, session, patch_preprocessing_db):
        _seed(
            session,
            [_user(1), _user(2)],
            [_movie(101), _movie(102)],
            [_rating(1, 101, 1.0), _rating(2, 102, 5.0)],
        )
        assert load_ratings()["rating"].notna().all()


# ─────────────────────────────────────────────────────────────────────────────
# 3. deduplicate
# ─────────────────────────────────────────────────────────────────────────────

class TestDeduplicate:
    """deduplicate keeps the last-by-rated_at rating per (user, movie) pair."""

    def test_no_duplicates_length_unchanged(self):
        df = _rdf((1, 101, 3.0, _T0), (1, 102, 4.0, _T0), (2, 101, 2.5, _T0))
        assert len(deduplicate(df)) == 3

    def test_single_duplicate_becomes_one_row(self):
        df = _rdf((1, 101, 3.0, _T0), (1, 101, 4.0, _T1))
        assert len(deduplicate(df)) == 1

    def test_keeps_latest_timestamp(self):
        """Of two ratings for the same (user, movie) the later one survives."""
        df = _rdf((1, 101, 3.0, _T0), (1, 101, 5.0, _T1))
        assert deduplicate(df).iloc[0]["rating"] == pytest.approx(5.0)

    def test_keeps_latest_of_three(self):
        df = _rdf((1, 101, 1.0, _T0), (1, 101, 3.0, _T1), (1, 101, 5.0, _T2))
        result = deduplicate(df)
        assert len(result) == 1
        assert result.iloc[0]["rating"] == pytest.approx(5.0)

    def test_different_users_same_movie_not_deduped(self):
        df = _rdf((1, 101, 3.0, _T0), (2, 101, 4.0, _T0))
        assert len(deduplicate(df)) == 2

    def test_same_user_different_movies_not_deduped(self):
        df = _rdf((1, 101, 3.0, _T0), (1, 102, 4.0, _T0))
        assert len(deduplicate(df)) == 2

    def test_index_is_reset_after_dedup(self):
        df = _rdf((1, 101, 3.0, _T0), (1, 101, 4.0, _T1))
        result = deduplicate(df)
        assert list(result.index) == list(range(len(result)))

    def test_empty_dataframe_returns_empty(self):
        df = pd.DataFrame(columns=["user_id", "movie_id", "rating", "rated_at"])
        assert deduplicate(df).empty

    def test_non_duplicate_rows_values_preserved(self):
        df = _rdf((1, 101, 3.0, _T0), (2, 102, 5.0, _T1), (3, 103, 1.5, _T2))
        result = deduplicate(df)
        assert set(zip(result["user_id"], result["movie_id"])) == {(1, 101), (2, 102), (3, 103)}

    def test_same_timestamp_deduped_to_one_row(self):
        """Identical timestamps: exactly one row kept per (user, movie)."""
        df = _rdf((1, 101, 3.0, _T0), (1, 101, 4.0, _T0))
        assert len(deduplicate(df)) == 1

    def test_original_dataframe_not_mutated(self):
        df = _rdf((1, 101, 3.0, _T0), (1, 101, 4.0, _T1))
        original_len = len(df)
        deduplicate(df)
        assert len(df) == original_len


# ─────────────────────────────────────────────────────────────────────────────
# 4. filter_rating_range
# ─────────────────────────────────────────────────────────────────────────────

class TestFilterRatingRange:
    """filter_rating_range keeps only ratings in [RATING_MIN, RATING_MAX]."""

    def test_min_boundary_is_kept(self):
        assert len(filter_rating_range(_rdf((1, 101, RATING_MIN)))) == 1

    def test_max_boundary_is_kept(self):
        assert len(filter_rating_range(_rdf((1, 101, RATING_MAX)))) == 1

    def test_just_below_min_is_removed(self):
        assert filter_rating_range(_rdf((1, 101, RATING_MIN - 0.01))).empty

    def test_just_above_max_is_removed(self):
        assert filter_rating_range(_rdf((1, 101, RATING_MAX + 0.01))).empty

    def test_zero_rating_removed(self):
        assert filter_rating_range(_rdf((1, 101, 0.0))).empty

    def test_negative_rating_removed(self):
        assert filter_rating_range(_rdf((1, 101, -1.0))).empty

    def test_large_rating_removed(self):
        assert filter_rating_range(_rdf((1, 101, 10.0))).empty

    def test_all_valid_all_kept(self):
        df = _rdf((1, 101, 1.0), (1, 102, 2.5), (1, 103, 5.0))
        assert len(filter_rating_range(df)) == 3

    def test_mixed_only_valid_kept(self):
        df = _rdf((1, 101, 0.0), (1, 102, 3.0), (1, 103, 6.0))
        result = filter_rating_range(df)
        assert len(result) == 1
        assert result.iloc[0]["movie_id"] == 102

    def test_empty_dataframe_stays_empty(self):
        df = pd.DataFrame(columns=["user_id", "movie_id", "rating", "rated_at"])
        assert filter_rating_range(df).empty

    def test_index_is_reset(self):
        df = _rdf((1, 101, 0.0), (1, 102, 3.0))
        result = filter_rating_range(df)
        assert list(result.index) == list(range(len(result)))

    def test_original_dataframe_not_mutated(self):
        df = _rdf((1, 101, 0.0), (1, 102, 3.0))
        original_len = len(df)
        filter_rating_range(df)
        assert len(df) == original_len


# ─────────────────────────────────────────────────────────────────────────────
# 5. apply_support_filters
# ─────────────────────────────────────────────────────────────────────────────

class TestApplySupportFilters:
    """
    apply_support_filters iteratively removes users/movies whose rating counts
    fall below their respective thresholds until no further removal occurs.
    """

    def test_all_meet_threshold_unchanged(self):
        # 3×3 grid; every user and movie has 3 ratings → all above min=2
        df = _rdf(*[(u, m, 3.0) for u in [1, 2, 3] for m in [101, 102, 103]])
        assert len(apply_support_filters(df, min_user_ratings=2, min_item_ratings=2)) == 9

    def test_user_below_threshold_removed(self):
        df = _rdf(
            (1, 101, 3.0), (1, 102, 4.0),   # user 1: 2 ratings (ok at min=2)
            (2, 101, 2.0),                    # user 2: 1 rating  → removed
        )
        result = apply_support_filters(df, min_user_ratings=2, min_item_ratings=1)
        assert 2 not in result["user_id"].values

    def test_item_below_threshold_removed(self):
        df = _rdf(
            (1, 101, 3.0), (2, 101, 4.0),   # movie 101: 2 ratings (ok)
            (1, 102, 2.0),                    # movie 102: 1 rating  → removed
        )
        result = apply_support_filters(df, min_user_ratings=1, min_item_ratings=2)
        assert 102 not in result["movie_id"].values

    def test_iterative_cascade_removal(self):
        """
        Removing a low-count user causes a movie's count to drop below the
        threshold, requiring another iteration.

        Setup (min_user=2, min_item=2):
          u1→m101,m102,m103   u2→m101,m102   u3→m103
        Round 1: u3 removed (1 < 2)
        Round 2: m103 now only has u1 (1 < 2) → removed
        Final:   u1-m101, u1-m102, u2-m101, u2-m102  (4 rows)
        """
        df = _rdf(
            (1, 101, 3.0), (1, 102, 4.0), (1, 103, 5.0),
            (2, 101, 2.5), (2, 102, 3.5),
            (3, 103, 1.0),
        )
        result = apply_support_filters(df, min_user_ratings=2, min_item_ratings=2)
        assert 3 not in result["user_id"].values
        assert 103 not in result["movie_id"].values
        assert len(result) == 4

    def test_custom_threshold_respected(self):
        # user 1 has 2 ratings; users 2 & 3 have 3 each → min=3 removes user 1
        df = _rdf(
            (1, 101, 3.0), (1, 102, 4.0),
            (2, 101, 2.0), (2, 102, 3.0), (2, 103, 4.0),
            (3, 101, 1.5), (3, 102, 2.5), (3, 103, 3.5),
        )
        result = apply_support_filters(df, min_user_ratings=3, min_item_ratings=1)
        assert 1 not in result["user_id"].values

    def test_empty_dataframe_stays_empty(self):
        df = pd.DataFrame(columns=["user_id", "movie_id", "rating", "rated_at"])
        assert apply_support_filters(df, min_user_ratings=1, min_item_ratings=1).empty

    def test_all_removed_when_none_qualify(self):
        # each user/movie has exactly 1 rating → all removed at min=2
        df = _rdf((1, 101, 3.0), (2, 102, 4.0))
        assert apply_support_filters(df, min_user_ratings=2, min_item_ratings=2).empty

    def test_index_reset_after_filtering(self):
        df = _rdf(
            (1, 101, 3.0), (1, 102, 4.0),
            (2, 101, 2.5), (2, 102, 3.5),
            (3, 103, 1.0),
        )
        result = apply_support_filters(df, min_user_ratings=2, min_item_ratings=1)
        assert list(result.index) == list(range(len(result)))

    def test_original_dataframe_not_mutated(self):
        df = _rdf((1, 101, 3.0), (2, 102, 4.0))
        original_len = len(df)
        apply_support_filters(df, min_user_ratings=2, min_item_ratings=2)
        assert len(df) == original_len

    def test_stable_grid_does_not_shrink(self):
        """A perfectly qualifying grid must not lose any rows."""
        df = _rdf(*[(u, m, 3.0) for u in [1, 2] for m in [101, 102]])
        result = apply_support_filters(df, min_user_ratings=2, min_item_ratings=2)
        assert len(result) == 4


# ─────────────────────────────────────────────────────────────────────────────
# 6. compute_stats
# ─────────────────────────────────────────────────────────────────────────────

class TestComputeStats:
    """
    Known dataset:
      u1: [3.0, 5.0] → mean=4.0, std=pandas-std([3,5])
      u2: [1.0, 3.0] → mean=2.0
      m101: [3.0, 1.0] → mean=2.0
      m102: [5.0, 3.0] → mean=4.0
      global mean = (3+5+1+3)/4 = 3.0
    """

    def _df(self):
        return _rdf((1, 101, 3.0), (1, 102, 5.0), (2, 101, 1.0), (2, 102, 3.0))

    def test_returns_three_items(self):
        assert len(compute_stats(self._df())) == 3

    def test_user_stats_columns(self):
        user_stats, _, _ = compute_stats(self._df())
        assert set(user_stats.columns) == {"user_id", "rating_count", "mean_rating", "std_rating"}

    def test_item_stats_columns(self):
        _, item_stats, _ = compute_stats(self._df())
        assert set(item_stats.columns) == {"movie_id", "rating_count", "mean_rating", "std_rating"}

    def test_user_rating_count(self):
        user_stats, _, _ = compute_stats(self._df())
        counts = user_stats.set_index("user_id")["rating_count"].to_dict()
        assert counts[1] == 2
        assert counts[2] == 2

    def test_item_rating_count(self):
        _, item_stats, _ = compute_stats(self._df())
        counts = item_stats.set_index("movie_id")["rating_count"].to_dict()
        assert counts[101] == 2
        assert counts[102] == 2

    def test_user_mean_rating(self):
        user_stats, _, _ = compute_stats(self._df())
        means = user_stats.set_index("user_id")["mean_rating"].to_dict()
        assert means[1] == pytest.approx(4.0)
        assert means[2] == pytest.approx(2.0)

    def test_item_mean_rating(self):
        _, item_stats, _ = compute_stats(self._df())
        means = item_stats.set_index("movie_id")["mean_rating"].to_dict()
        assert means[101] == pytest.approx(2.0)
        assert means[102] == pytest.approx(4.0)

    def test_global_mean_correct(self):
        _, _, gm = compute_stats(self._df())
        assert gm == pytest.approx(3.0)

    def test_global_mean_is_float(self):
        _, _, gm = compute_stats(self._df())
        assert isinstance(gm, float)

    def test_single_rating_user_std_zero_not_nan(self):
        """A user with one rating must have std_rating = 0.0, never NaN."""
        df = _rdf((1, 101, 3.0), (2, 102, 4.0))
        user_stats, _, _ = compute_stats(df)
        for _, row in user_stats.iterrows():
            assert row["std_rating"] == pytest.approx(0.0)

    def test_single_rating_item_std_zero_not_nan(self):
        df = _rdf((1, 101, 3.0), (2, 102, 4.0))
        _, item_stats, _ = compute_stats(df)
        for _, row in item_stats.iterrows():
            assert row["std_rating"] == pytest.approx(0.0)

    def test_user_std_matches_pandas_ddof1(self):
        """std_rating must be the pandas sample std (ddof=1)."""
        user_stats, _, _ = compute_stats(self._df())
        stds = user_stats.set_index("user_id")["std_rating"].to_dict()
        expected = pd.Series([3.0, 5.0]).std()
        assert stds[1] == pytest.approx(expected)

    def test_all_users_present_in_user_stats(self):
        user_stats, _, _ = compute_stats(self._df())
        assert set(user_stats["user_id"]) == {1, 2}

    def test_all_movies_present_in_item_stats(self):
        _, item_stats, _ = compute_stats(self._df())
        assert set(item_stats["movie_id"]) == {101, 102}

    def test_global_mean_three_users(self):
        df = _rdf((1, 101, 2.0), (2, 101, 4.0), (3, 101, 6.0))
        _, _, gm = compute_stats(df)
        assert gm == pytest.approx(4.0)


# ─────────────────────────────────────────────────────────────────────────────
# 7. save_stats
# ─────────────────────────────────────────────────────────────────────────────

class TestSaveStats:
    """save_stats must call replace_all with the right model types and ORM objects."""

    def _inputs(self):
        us = _user_stats((1, 5, 3.5, 0.8), (2, 8, 4.0, 0.5))
        is_ = _item_stats((101, 6, 2.5, 1.0), (102, 4, 3.8, 0.7))
        return us, is_

    # --- replace_all call signature -----------------------------------------

    def test_replace_all_called_once(self, patch_preprocessing_db, monkeypatch):
        calls = []
        monkeypatch.setattr(pp, "replace_all", lambda dm, objs: calls.append((dm, objs)))
        save_stats(*self._inputs())
        assert len(calls) == 1

    def test_replace_all_receives_userstat_and_itemstat_models(self, patch_preprocessing_db, monkeypatch):
        calls = []
        monkeypatch.setattr(pp, "replace_all", lambda dm, objs: calls.append((dm, objs)))
        save_stats(*self._inputs())
        delete_models = calls[0][0]
        assert models.UserStat in delete_models
        assert models.ItemStat in delete_models

    def test_correct_number_of_userstat_objects(self, patch_preprocessing_db, monkeypatch):
        calls = []
        monkeypatch.setattr(pp, "replace_all", lambda dm, objs: calls.append((dm, objs)))
        save_stats(*self._inputs())
        user_objs = [o for o in calls[0][1] if isinstance(o, models.UserStat)]
        assert len(user_objs) == 2

    def test_correct_number_of_itemstat_objects(self, patch_preprocessing_db, monkeypatch):
        calls = []
        monkeypatch.setattr(pp, "replace_all", lambda dm, objs: calls.append((dm, objs)))
        save_stats(*self._inputs())
        item_objs = [o for o in calls[0][1] if isinstance(o, models.ItemStat)]
        assert len(item_objs) == 2

    # --- ORM object values --------------------------------------------------

    def test_userstat_values_correct(self, patch_preprocessing_db, monkeypatch):
        calls = []
        monkeypatch.setattr(pp, "replace_all", lambda dm, objs: calls.append((dm, objs)))
        save_stats(*self._inputs())
        by_id = {o.user_id: o for o in calls[0][1] if isinstance(o, models.UserStat)}
        assert by_id[1].rating_count == 5
        assert by_id[1].mean_rating == pytest.approx(3.5)
        assert by_id[1].std_rating == pytest.approx(0.8)
        assert by_id[2].rating_count == 8
        assert by_id[2].mean_rating == pytest.approx(4.0)

    def test_itemstat_values_correct(self, patch_preprocessing_db, monkeypatch):
        calls = []
        monkeypatch.setattr(pp, "replace_all", lambda dm, objs: calls.append((dm, objs)))
        save_stats(*self._inputs())
        by_id = {o.movie_id: o for o in calls[0][1] if isinstance(o, models.ItemStat)}
        assert by_id[101].rating_count == 6
        assert by_id[101].mean_rating == pytest.approx(2.5)
        assert by_id[101].std_rating == pytest.approx(1.0)
        assert by_id[102].rating_count == 4
        assert by_id[102].mean_rating == pytest.approx(3.8)

    # --- DB persistence (uses the real patched replace_all) -----------------

    def test_persists_to_db(self, session, patch_preprocessing_db):
        """After save_stats, the in-memory DB contains the correct rows."""
        _seed(session, [_user(1), _user(2)], [_movie(101), _movie(102)])
        save_stats(*self._inputs())
        session.expire_all()
        assert session.query(models.UserStat).count() == 2
        assert session.query(models.ItemStat).count() == 2

    def test_replaces_existing_stats(self, session, patch_preprocessing_db):
        """A second call to save_stats replaces the first call's rows entirely."""
        _seed(session, [_user(1), _user(2), _user(3)], [_movie(101), _movie(102), _movie(103)])

        save_stats(*self._inputs())          # inserts users 1 & 2, movies 101 & 102

        new_us = _user_stats((3, 10, 4.5, 0.2))
        new_is = _item_stats((103, 3, 3.0, 0.5))
        save_stats(new_us, new_is)           # should replace with user 3, movie 103 only

        session.expire_all()
        user_rows = session.query(models.UserStat).all()
        assert len(user_rows) == 1
        assert user_rows[0].user_id == 3


# ─────────────────────────────────────────────────────────────────────────────
# 8. build_center_ratings
# ─────────────────────────────────────────────────────────────────────────────

class TestBuildCenterRatings:
    """centered_rating = rating − user_mean_rating for every row."""

    def test_returns_new_dataframe(self):
        df = _rdf((1, 101, 3.0), (1, 102, 5.0))
        result = build_center_ratings(df, _user_stats((1, 2, 4.0, 1.0)))
        assert result is not df

    def test_original_not_mutated(self):
        df = _rdf((1, 101, 3.0), (1, 102, 5.0))
        original_cols = list(df.columns)
        build_center_ratings(df, _user_stats((1, 2, 4.0, 1.0)))
        assert list(df.columns) == original_cols
        assert "centered_rating" not in df.columns

    def test_centered_rating_column_added(self):
        df = _rdf((1, 101, 3.0))
        result = build_center_ratings(df, _user_stats((1, 1, 3.0, 0.0)))
        assert "centered_rating" in result.columns

    def test_centered_values_correct(self):
        df = _rdf((1, 101, 3.0), (1, 102, 5.0))
        result = build_center_ratings(df, _user_stats((1, 2, 4.0, 1.0)))
        assert list(result["centered_rating"]) == pytest.approx([-1.0, 1.0])

    def test_different_users_use_own_means(self):
        df = _rdf((1, 101, 4.0), (2, 102, 2.0))
        us = _user_stats((1, 1, 4.0, 0.0), (2, 1, 2.0, 0.0))
        result = build_center_ratings(df, us)
        centered = result.set_index("user_id")["centered_rating"].to_dict()
        assert centered[1] == pytest.approx(0.0)
        assert centered[2] == pytest.approx(0.0)

    def test_zero_when_rating_equals_mean(self):
        df = _rdf((1, 101, 3.5))
        result = build_center_ratings(df, _user_stats((1, 1, 3.5, 0.0)))
        assert result.iloc[0]["centered_rating"] == pytest.approx(0.0)

    def test_negative_centered_when_below_mean(self):
        df = _rdf((1, 101, 2.0))
        result = build_center_ratings(df, _user_stats((1, 1, 3.0, 0.0)))
        assert result.iloc[0]["centered_rating"] == pytest.approx(-1.0)

    def test_positive_centered_when_above_mean(self):
        df = _rdf((1, 101, 5.0))
        result = build_center_ratings(df, _user_stats((1, 1, 3.0, 0.0)))
        assert result.iloc[0]["centered_rating"] == pytest.approx(2.0)

    def test_original_rating_column_preserved(self):
        df = _rdf((1, 101, 3.0))
        result = build_center_ratings(df, _user_stats((1, 1, 4.0, 0.0)))
        assert result.iloc[0]["rating"] == pytest.approx(3.0)

    def test_all_five_ratings_centered_correctly(self):
        ratings = [1.0, 2.0, 3.0, 4.0, 5.0]
        mean = sum(ratings) / len(ratings)   # 3.0
        df = _rdf(*[(1, 100 + i, r) for i, r in enumerate(ratings)])
        result = build_center_ratings(df, _user_stats((1, 5, mean, 1.58)))
        for orig, centered in zip(ratings, result["centered_rating"]):
            assert centered == pytest.approx(orig - mean)


# ─────────────────────────────────────────────────────────────────────────────
# 9. build_lookup_dicts
# ─────────────────────────────────────────────────────────────────────────────

class TestBuildLookupDicts:
    """
    build_lookup_dicts(df) → (user_to_items, item_to_users)
      user_to_items[user_id][movie_id] = rating
      item_to_users[movie_id][user_id] = rating
    """

    def _df(self):
        return _rdf((1, 101, 3.0), (1, 102, 4.0), (2, 101, 2.5), (2, 103, 5.0))

    def test_returns_two_dicts(self):
        assert len(build_lookup_dicts(self._df())) == 2

    def test_user_to_items_has_all_users(self):
        u2i, _ = build_lookup_dicts(self._df())
        assert set(u2i.keys()) == {1, 2}

    def test_item_to_users_has_all_movies(self):
        _, i2u = build_lookup_dicts(self._df())
        assert set(i2u.keys()) == {101, 102, 103}

    def test_user_to_items_correct_movie_keys(self):
        u2i, _ = build_lookup_dicts(self._df())
        assert set(u2i[1].keys()) == {101, 102}
        assert set(u2i[2].keys()) == {101, 103}

    def test_item_to_users_correct_user_keys(self):
        _, i2u = build_lookup_dicts(self._df())
        assert set(i2u[101].keys()) == {1, 2}
        assert set(i2u[102].keys()) == {1}
        assert set(i2u[103].keys()) == {2}

    def test_user_to_items_rating_values(self):
        u2i, _ = build_lookup_dicts(self._df())
        assert u2i[1][101] == pytest.approx(3.0)
        assert u2i[1][102] == pytest.approx(4.0)
        assert u2i[2][101] == pytest.approx(2.5)
        assert u2i[2][103] == pytest.approx(5.0)

    def test_item_to_users_rating_values(self):
        _, i2u = build_lookup_dicts(self._df())
        assert i2u[101][1] == pytest.approx(3.0)
        assert i2u[101][2] == pytest.approx(2.5)
        assert i2u[102][1] == pytest.approx(4.0)
        assert i2u[103][2] == pytest.approx(5.0)

    def test_bidirectional_consistency(self):
        """Every rating in user_to_items must match item_to_users and vice-versa."""
        u2i, i2u = build_lookup_dicts(self._df())
        for uid, items in u2i.items():
            for mid, r in items.items():
                assert i2u[mid][uid] == pytest.approx(r)

    def test_empty_dataframe_returns_empty_dicts(self):
        df = pd.DataFrame(columns=["user_id", "movie_id", "rating", "rated_at"])
        u2i, i2u = build_lookup_dicts(df)
        assert u2i == {}
        assert i2u == {}

    def test_single_entry(self):
        u2i, i2u = build_lookup_dicts(_rdf((42, 999, 4.5)))
        assert u2i == {42: {999: 4.5}}
        assert i2u == {999: {42: 4.5}}

    def test_uses_rating_not_centered_rating(self):
        """A centered_rating column must not affect the stored values."""
        df = _rdf((1, 101, 3.0))
        df["centered_rating"] = -99.0   # garbage sentinel
        u2i, i2u = build_lookup_dicts(df)
        assert u2i[1][101] == pytest.approx(3.0)
        assert i2u[101][1] == pytest.approx(3.0)


# ─────────────────────────────────────────────────────────────────────────────
# 10. preprocess  (full pipeline integration)
# ─────────────────────────────────────────────────────────────────────────────

class TestPreprocess:
    """
    End-to-end tests for preprocess().
    Uses min_user=2, min_item=2 so a 3×3 grid (9 ratings) passes the filters.
    """

    def _seed_grid(self, session, n_users=3, n_movies=3, base_rating=3.0):
        users  = [_user(u) for u in range(1, n_users + 1)]
        movies = [_movie(m) for m in range(101, 101 + n_movies)]
        ratings = [
            _rating(u, m, base_rating)
            for u in range(1, n_users + 1)
            for m in range(101, 101 + n_movies)
        ]
        _seed(session, users, movies, ratings)

    # ── return-value shape ────────────────────────────────────────────────────

    def test_returns_four_items(self, session, patch_preprocessing_db):
        self._seed_grid(session)
        assert len(preprocess(min_user_ratings=2, min_item_ratings=2)) == 4

    def test_first_item_is_dataframe(self, session, patch_preprocessing_db):
        self._seed_grid(session)
        df, _, _, _ = preprocess(min_user_ratings=2, min_item_ratings=2)
        assert isinstance(df, pd.DataFrame)

    def test_second_item_is_dict(self, session, patch_preprocessing_db):
        self._seed_grid(session)
        _, u2i, _, _ = preprocess(min_user_ratings=2, min_item_ratings=2)
        assert isinstance(u2i, dict)

    def test_third_item_is_dict(self, session, patch_preprocessing_db):
        self._seed_grid(session)
        _, _, i2u, _ = preprocess(min_user_ratings=2, min_item_ratings=2)
        assert isinstance(i2u, dict)

    def test_fourth_item_is_float(self, session, patch_preprocessing_db):
        self._seed_grid(session)
        _, _, _, gm = preprocess(min_user_ratings=2, min_item_ratings=2)
        assert isinstance(gm, float)

    # ── DataFrame columns ────────────────────────────────────────────────────

    def test_df_has_required_columns(self, session, patch_preprocessing_db):
        self._seed_grid(session)
        df, _, _, _ = preprocess(min_user_ratings=2, min_item_ratings=2)
        assert {"user_id", "movie_id", "rating", "rated_at", "centered_rating"}.issubset(df.columns)

    # ── global mean ──────────────────────────────────────────────────────────

    def test_global_mean_uniform_ratings(self, session, patch_preprocessing_db):
        """Uniform 3.0 ratings → global mean must be exactly 3.0."""
        self._seed_grid(session, base_rating=3.0)
        _, _, _, gm = preprocess(min_user_ratings=2, min_item_ratings=2)
        assert gm == pytest.approx(3.0)

    def test_global_mean_mixed_ratings(self, session, patch_preprocessing_db):
        users  = [_user(u) for u in [1, 2, 3]]
        movies = [_movie(m) for m in [101, 102, 103]]
        # Three users each rating [1, 3, 5] → mean = 3
        ratings = [
            _rating(u, m, v)
            for u in [1, 2, 3]
            for m, v in [(101, 1.0), (102, 3.0), (103, 5.0)]
        ]
        _seed(session, users, movies, ratings)
        _, _, _, gm = preprocess(min_user_ratings=2, min_item_ratings=2)
        assert gm == pytest.approx(3.0)

    # ── centered_rating ───────────────────────────────────────────────────────

    def test_centered_rating_zero_for_uniform(self, session, patch_preprocessing_db):
        """Uniform ratings → every user's mean equals their rating → centered = 0."""
        self._seed_grid(session, base_rating=3.0)
        df, _, _, _ = preprocess(min_user_ratings=2, min_item_ratings=2)
        assert (df["centered_rating"].abs() < 1e-9).all()

    def test_centered_rating_sums_to_zero_per_user(self, session, patch_preprocessing_db):
        """Sum of centered ratings per user must be ≈ 0 (mean subtracted)."""
        users  = [_user(u) for u in [1, 2, 3]]
        movies = [_movie(m) for m in [101, 102, 103]]
        ratings = [
            _rating(1, 101, 2.0), _rating(1, 102, 4.0), _rating(1, 103, 6.0),
            _rating(2, 101, 1.0), _rating(2, 102, 3.0), _rating(2, 103, 5.0),
            _rating(3, 101, 3.0), _rating(3, 102, 3.0), _rating(3, 103, 3.0),
        ]
        _seed(session, users, movies, ratings)
        df, _, _, _ = preprocess(min_user_ratings=2, min_item_ratings=2)
        for uid in df["user_id"].unique():
            total = df[df["user_id"] == uid]["centered_rating"].sum()
            assert abs(total) < 1e-9, f"User {uid} centered sum = {total}, expected ≈ 0"

    # ── lookup dicts ─────────────────────────────────────────────────────────

    def test_user_to_items_all_users_present(self, session, patch_preprocessing_db):
        self._seed_grid(session, n_users=3, n_movies=3)
        _, u2i, _, _ = preprocess(min_user_ratings=2, min_item_ratings=2)
        assert set(u2i.keys()) == {1, 2, 3}

    def test_item_to_users_all_movies_present(self, session, patch_preprocessing_db):
        self._seed_grid(session, n_users=3, n_movies=3)
        _, _, i2u, _ = preprocess(min_user_ratings=2, min_item_ratings=2)
        assert set(i2u.keys()) == {101, 102, 103}

    def test_user_to_items_stores_original_rating(self, session, patch_preprocessing_db):
        """Lookup dicts must store the original rating, not the centered value."""
        self._seed_grid(session)
        df, u2i, _, _ = preprocess(min_user_ratings=2, min_item_ratings=2)
        for _, row in df.iterrows():
            assert u2i[row["user_id"]][row["movie_id"]] == pytest.approx(row["rating"])

    def test_item_to_users_stores_original_rating(self, session, patch_preprocessing_db):
        self._seed_grid(session)
        df, _, i2u, _ = preprocess(min_user_ratings=2, min_item_ratings=2)
        for _, row in df.iterrows():
            assert i2u[row["movie_id"]][row["user_id"]] == pytest.approx(row["rating"])

    # ── stats saved to DB ────────────────────────────────────────────────────

    def test_user_stats_written_to_db(self, session, patch_preprocessing_db):
        self._seed_grid(session, n_users=3, n_movies=3)
        preprocess(min_user_ratings=2, min_item_ratings=2)
        session.expire_all()
        assert session.query(models.UserStat).count() == 3

    def test_item_stats_written_to_db(self, session, patch_preprocessing_db):
        self._seed_grid(session, n_users=3, n_movies=3)
        preprocess(min_user_ratings=2, min_item_ratings=2)
        session.expire_all()
        assert session.query(models.ItemStat).count() == 3

    def test_user_stat_mean_correct_for_uniform(self, session, patch_preprocessing_db):
        """Uniform 3.0 grid → every user_stat mean_rating == 3.0."""
        self._seed_grid(session, base_rating=3.0)
        preprocess(min_user_ratings=2, min_item_ratings=2)
        session.expire_all()
        for stat in session.query(models.UserStat).all():
            assert stat.mean_rating == pytest.approx(3.0)

    # ── range filter applied ─────────────────────────────────────────────────

    def test_all_output_ratings_in_valid_range(self, session, patch_preprocessing_db):
        self._seed_grid(session, base_rating=3.0)
        df, _, _, _ = preprocess(min_user_ratings=2, min_item_ratings=2)
        assert ((df["rating"] >= RATING_MIN) & (df["rating"] <= RATING_MAX)).all()

    # ── support filter applied ────────────────────────────────────────────────

    def test_low_count_user_excluded(self, session, patch_preprocessing_db):
        """A user with only 1 rating must not appear in the result (min_user=2)."""
        users  = [_user(u) for u in [1, 2, 3, 4]]
        movies = [_movie(m) for m in [101, 102, 103]]
        ratings = [
            _rating(u, m, 3.0) for u in [1, 2, 3] for m in [101, 102, 103]
        ] + [_rating(4, 101, 3.0)]
        _seed(session, users, movies, ratings)
        df, u2i, _, _ = preprocess(min_user_ratings=2, min_item_ratings=2)
        assert 4 not in u2i
        assert 4 not in df["user_id"].values

    # ── deduplication applied ────────────────────────────────────────────────

    def test_no_duplicate_user_movie_pairs_in_output(self, session, patch_preprocessing_db):
        self._seed_grid(session)
        df, _, _, _ = preprocess(min_user_ratings=2, min_item_ratings=2)
        pairs = list(zip(df["user_id"], df["movie_id"]))
        assert len(pairs) == len(set(pairs))

    # ── real DB not touched ──────────────────────────────────────────────────

    def test_get_db_invoked_through_patch(self, session, patch_preprocessing_db, monkeypatch):
        """
        Verify preprocessing's get_db was the patched version by recording calls.
        If the count is ≥ 1 we know the in-memory path was taken and the real
        app.db was never opened.
        """
        log = []
        real = pp.get_db

        def recording():
            log.append(1)
            return real()

        monkeypatch.setattr(pp, "get_db", recording)
        self._seed_grid(session)
        preprocess(min_user_ratings=2, min_item_ratings=2)
        assert len(log) >= 1
