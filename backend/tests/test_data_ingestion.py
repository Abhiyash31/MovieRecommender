"""
Detailed tests for utils/data_ingestion.py

Strategy
--------
* A single in-memory SQLite engine is created once per test session
  (scope="session") so table DDL only runs once.
* Each test function gets a fresh database state via the `clear_tables`
  autouse fixture, which deletes all rows after the test completes.
* The `patch_db` autouse fixture swaps out the real db module's engine /
  session factory AND re-patches the names that data_ingestion already
  imported from db (because Python binds names at import time, so patching
  the db module alone would not affect data_ingestion's local references).
* CSV-loading helpers in data_ingestion are monkeypatched per test with
  small, deterministic DataFrames so tests never touch the real CSV files.
"""

import sys
from pathlib import Path
from datetime import datetime, timezone, timedelta

import pytest
import pandas as pd
from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import sessionmaker

# ── sys.path is set by conftest.py ────────────────────────────────────────────

import db as db_module
from data.models import Base, User, Movie, Genre, Rating, Tag, Link, UserStat, ItemStat
import utils.ingest_data as di


# ─────────────────────────────────────────────────────────────────────────────
# Small, deterministic sample DataFrames that mirror the real CSV schemas
# ─────────────────────────────────────────────────────────────────────────────

# Three movies:
#   movie 1 – has a year in the title, multiple genres
#   movie 2 – has a year in the title, multiple genres
#   movie 3 – no year in title, "(no genres listed)"
SAMPLE_MOVIES_DF = pd.DataFrame(
    {
        "movieId": [1, 2, 3],
        "title": [
            "Toy Story (1995)",
            "Jumanji (1995)",
            "No Year Movie",
        ],
        "genres": [
            "Adventure|Animation|Children|Comedy|Fantasy",
            "Adventure|Children|Fantasy",
            "(no genres listed)",
        ],
    }
)

# Two users (1 and 2) rating movies 1 and 2
SAMPLE_RATINGS_DF = pd.DataFrame(
    {
        "userId": [1, 1, 2],
        "movieId": [1, 2, 1],
        "rating": [4.0, 3.5, 5.0],
        "timestamp": [964982703, 964981247, 964981280],
    }
)

# Two tags referencing the two users and two movies
SAMPLE_TAGS_DF = pd.DataFrame(
    {
        "userId": [1, 2],
        "movieId": [1, 2],
        "tag": ["funny", "action-packed"],
        "timestamp": [1445714994, 1445714996],
    }
)

# Links for all three movies
SAMPLE_LINKS_DF = pd.DataFrame(
    {
        "movieId": [1, 2, 3],
        "imdbId": [114709, 113497, 113228],
        "tmdbId": [862, 8844, 15602],
    }
)


# ─────────────────────────────────────────────────────────────────────────────
# Session-scoped engine (DDL runs once)
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def test_engine():
    """
    Single in-memory SQLite engine for the whole test session.
    All tables are created once here and destroyed at the end.
    """
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
    )

    @event.listens_for(engine, "connect")
    def _enable_foreign_keys(dbapi_conn, _conn_record):
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(bind=engine)
    yield engine
    Base.metadata.drop_all(bind=engine)
    engine.dispose()


# ─────────────────────────────────────────────────────────────────────────────
# Per-test fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def session(test_engine):
    """Provide a live SQLAlchemy session for assertions inside tests."""
    TestSession = sessionmaker(bind=test_engine)
    s = TestSession()
    yield s
    s.close()


@pytest.fixture(autouse=True)
def patch_db(monkeypatch, test_engine):
    """
    Replace all database interaction in both the `db` module and
    `utils.data_ingestion` (which imported those names at import time)
    with versions that use the in-memory test engine.
    """
    TestSession = sessionmaker(bind=test_engine)

    def _get_db():
        return TestSession()

    def _insert_many(objs):
        s = TestSession()
        s.add_all(objs)
        s.commit()
        s.close()

    def _insert_one(obj):
        s = TestSession()
        s.add(obj)
        s.commit()
        s.close()

    # Patch the db module itself
    monkeypatch.setattr(db_module, "get_db", _get_db)
    monkeypatch.setattr(db_module, "insert_many", _insert_many)
    monkeypatch.setattr(db_module, "insert_one", _insert_one)

    # Patch the names that data_ingestion already bound from db at import time
    monkeypatch.setattr(di, "insert_many", _insert_many)


@pytest.fixture(autouse=True)
def clear_tables(test_engine):
    """
    After every test function, truncate every table so the next test
    starts with an empty database.  FK checks are disabled during the
    wipe so we can delete in any order without constraint errors.
    """
    yield  # let the test run first
    with test_engine.connect() as conn:
        conn.execute(text("PRAGMA foreign_keys=OFF"))
        for table in reversed(Base.metadata.sorted_tables):
            conn.execute(table.delete())
        conn.execute(text("PRAGMA foreign_keys=ON"))
        conn.commit()


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _seed_users(monkeypatch):
    """Insert the users referenced by SAMPLE_RATINGS_DF."""
    monkeypatch.setattr(di, "load_ratings_csv", lambda: SAMPLE_RATINGS_DF)
    di.ingest_users()


def _seed_movies(monkeypatch):
    """Insert the movies from SAMPLE_MOVIES_DF."""
    monkeypatch.setattr(di, "load_movies_csv", lambda: SAMPLE_MOVIES_DF)
    di.ingest_movies()


# ─────────────────────────────────────────────────────────────────────────────
# Tests: load_csv helpers
# ─────────────────────────────────────────────────────────────────────────────

class TestLoadCSVHelpers:
    """Verify that load_csv returns an empty DataFrame on bad paths."""

    def test_load_csv_bad_path_returns_empty_dataframe(self):
        df = di.load_csv("/nonexistent/path/file.csv")
        assert isinstance(df, pd.DataFrame)
        assert df.empty

    def test_convert_to_utc_returns_aware_datetime(self):
        ts = 964982703
        result = di.convert_to_utc(ts)
        assert isinstance(result, datetime)
        assert result.tzinfo is not None
        # The offset must be UTC
        assert result.utcoffset() == timedelta(0)

    def test_convert_to_utc_value(self):
        # Known Unix timestamp → known UTC datetime
        ts = 0
        result = di.convert_to_utc(ts)
        assert result == datetime(1970, 1, 1, tzinfo=timezone.utc)


# ─────────────────────────────────────────────────────────────────────────────
# Tests: ingest_users
# ─────────────────────────────────────────────────────────────────────────────

class TestIngestUsers:
    def test_correct_count(self, monkeypatch, session):
        """Unique userId values in ratings become one User row each."""
        monkeypatch.setattr(di, "load_ratings_csv", lambda: SAMPLE_RATINGS_DF)
        di.ingest_users()

        users = session.query(User).all()
        # SAMPLE_RATINGS_DF has userId 1 and 2
        assert len(users) == 2

    def test_correct_ids(self, monkeypatch, session):
        monkeypatch.setattr(di, "load_ratings_csv", lambda: SAMPLE_RATINGS_DF)
        di.ingest_users()

        ids = {u.user_id for u in session.query(User).all()}
        assert ids == {1, 2}

    def test_no_duplicate_users(self, monkeypatch, session):
        """Each unique userId appears exactly once even if they have many ratings."""
        df = pd.DataFrame(
            {
                "userId": [1, 1, 1, 2, 2],
                "movieId": [1, 2, 3, 1, 2],
                "rating": [4.0, 3.5, 2.0, 5.0, 4.0],
                "timestamp": [964982703, 964981247, 964981248, 964981280, 964981290],
            }
        )
        monkeypatch.setattr(di, "load_ratings_csv", lambda: df)
        di.ingest_users()

        assert session.query(User).count() == 2

    def test_single_user(self, monkeypatch, session):
        df = pd.DataFrame(
            {"userId": [42], "movieId": [1], "rating": [3.0], "timestamp": [100000]}
        )
        monkeypatch.setattr(di, "load_ratings_csv", lambda: df)
        di.ingest_users()

        users = session.query(User).all()
        assert len(users) == 1
        assert users[0].user_id == 42


# ─────────────────────────────────────────────────────────────────────────────
# Tests: ingest_movies
# ─────────────────────────────────────────────────────────────────────────────

class TestIngestMovies:
    def test_correct_count(self, monkeypatch, session):
        monkeypatch.setattr(di, "load_movies_csv", lambda: SAMPLE_MOVIES_DF)
        di.ingest_movies()

        assert session.query(Movie).count() == 3

    def test_year_extracted_from_title(self, monkeypatch, session):
        monkeypatch.setattr(di, "load_movies_csv", lambda: SAMPLE_MOVIES_DF)
        di.ingest_movies()

        toy_story = session.query(Movie).filter_by(movie_id=1).one()
        assert toy_story.release_year == 1995
        assert toy_story.title == "Toy Story"

    def test_year_removed_from_title_string(self, monkeypatch, session):
        """The stored title must not contain the parenthesised year."""
        monkeypatch.setattr(di, "load_movies_csv", lambda: SAMPLE_MOVIES_DF)
        di.ingest_movies()

        jumanji = session.query(Movie).filter_by(movie_id=2).one()
        assert "1995" not in jumanji.title
        assert jumanji.title == "Jumanji"

    def test_no_year_movie_has_none_release_year(self, monkeypatch, session):
        monkeypatch.setattr(di, "load_movies_csv", lambda: SAMPLE_MOVIES_DF)
        di.ingest_movies()

        no_year = session.query(Movie).filter_by(movie_id=3).one()
        assert no_year.release_year is None
        assert no_year.title == "No Year Movie"

    def test_movie_ids_correct(self, monkeypatch, session):
        monkeypatch.setattr(di, "load_movies_csv", lambda: SAMPLE_MOVIES_DF)
        di.ingest_movies()

        ids = {m.movie_id for m in session.query(Movie).all()}
        assert ids == {1, 2, 3}

    def test_title_with_year_only_at_end(self, monkeypatch, session):
        """A year embedded in the middle of the title is NOT extracted."""
        df = pd.DataFrame(
            {
                "movieId": [99],
                "title": ["2001: A Space Odyssey (1968)"],
                "genres": ["Sci-Fi"],
            }
        )
        monkeypatch.setattr(di, "load_movies_csv", lambda: df)
        di.ingest_movies()

        movie = session.query(Movie).filter_by(movie_id=99).one()
        assert movie.release_year == 1968
        assert movie.title == "2001: A Space Odyssey"


# ─────────────────────────────────────────────────────────────────────────────
# Tests: ingest_genres
# ─────────────────────────────────────────────────────────────────────────────

class TestIngestGenres:
    def test_genres_split_correctly(self, monkeypatch, session):
        _seed_movies(monkeypatch)
        monkeypatch.setattr(di, "load_movies_csv", lambda: SAMPLE_MOVIES_DF)
        di.ingest_genres()

        # movie 1 has 5 genres, movie 2 has 3, movie 3 has "(no genres listed)"
        genres = session.query(Genre).all()
        assert len(genres) == 8

    def test_no_genres_listed_is_skipped(self, monkeypatch, session):
        _seed_movies(monkeypatch)
        monkeypatch.setattr(di, "load_movies_csv", lambda: SAMPLE_MOVIES_DF)
        di.ingest_genres()

        genres_for_3 = session.query(Genre).filter_by(movie_id=3).all()
        assert genres_for_3 == []

    def test_genre_names_correct(self, monkeypatch, session):
        _seed_movies(monkeypatch)
        monkeypatch.setattr(di, "load_movies_csv", lambda: SAMPLE_MOVIES_DF)
        di.ingest_genres()

        names_for_1 = {
            g.genre for g in session.query(Genre).filter_by(movie_id=1).all()
        }
        assert names_for_1 == {"Adventure", "Animation", "Children", "Comedy", "Fantasy"}

    def test_empty_genre_string_is_skipped(self, monkeypatch, session):
        df = pd.DataFrame(
            {
                "movieId": [10],
                "title": ["Empty Genre Film (2000)"],
                "genres": [""],
            }
        )
        # seed movie 10 first
        monkeypatch.setattr(di, "load_movies_csv", lambda: df)
        di.ingest_movies()
        di.ingest_genres()

        assert session.query(Genre).filter_by(movie_id=10).count() == 0

    def test_single_genre_movie(self, monkeypatch, session):
        df = pd.DataFrame(
            {"movieId": [20], "title": ["Solo Genre (2020)"], "genres": ["Drama"]}
        )
        monkeypatch.setattr(di, "load_movies_csv", lambda: df)
        di.ingest_movies()
        di.ingest_genres()

        genres = session.query(Genre).filter_by(movie_id=20).all()
        assert len(genres) == 1
        assert genres[0].genre == "Drama"


# ─────────────────────────────────────────────────────────────────────────────
# Tests: ingest_ratings
# ─────────────────────────────────────────────────────────────────────────────

class TestIngestRatings:
    def _seed_prerequisites(self, monkeypatch):
        _seed_users(monkeypatch)
        _seed_movies(monkeypatch)

    def test_correct_count(self, monkeypatch, session):
        self._seed_prerequisites(monkeypatch)
        monkeypatch.setattr(di, "load_ratings_csv", lambda: SAMPLE_RATINGS_DF)
        di.ingest_ratings()

        assert session.query(Rating).count() == 3

    def test_rating_values_correct(self, monkeypatch, session):
        self._seed_prerequisites(monkeypatch)
        monkeypatch.setattr(di, "load_ratings_csv", lambda: SAMPLE_RATINGS_DF)
        di.ingest_ratings()

        r = session.query(Rating).filter_by(user_id=1, movie_id=1).one()
        assert r.rating == 4.0

    def test_timestamp_converted_to_utc_datetime(self, monkeypatch, session):
        self._seed_prerequisites(monkeypatch)
        monkeypatch.setattr(di, "load_ratings_csv", lambda: SAMPLE_RATINGS_DF)
        di.ingest_ratings()

        r = session.query(Rating).filter_by(user_id=1, movie_id=1).one()
        assert isinstance(r.rated_at, datetime)
        # SQLite strips timezone info on storage; compare the naive datetime value
        expected = datetime.fromtimestamp(964982703, tz=timezone.utc).replace(tzinfo=None)
        assert r.rated_at.replace(tzinfo=None) == expected

    def test_all_user_movie_combinations(self, monkeypatch, session):
        self._seed_prerequisites(monkeypatch)
        monkeypatch.setattr(di, "load_ratings_csv", lambda: SAMPLE_RATINGS_DF)
        di.ingest_ratings()

        pairs = {(r.user_id, r.movie_id) for r in session.query(Rating).all()}
        assert pairs == {(1, 1), (1, 2), (2, 1)}

    def test_rating_for_user2(self, monkeypatch, session):
        self._seed_prerequisites(monkeypatch)
        monkeypatch.setattr(di, "load_ratings_csv", lambda: SAMPLE_RATINGS_DF)
        di.ingest_ratings()

        r = session.query(Rating).filter_by(user_id=2, movie_id=1).one()
        assert r.rating == 5.0


# ─────────────────────────────────────────────────────────────────────────────
# Tests: ingest_tags
# ─────────────────────────────────────────────────────────────────────────────

class TestIngestTags:
    def _seed_prerequisites(self, monkeypatch):
        _seed_users(monkeypatch)
        _seed_movies(monkeypatch)

    def test_correct_count(self, monkeypatch, session):
        self._seed_prerequisites(monkeypatch)
        monkeypatch.setattr(di, "load_tags_csv", lambda: SAMPLE_TAGS_DF)
        di.ingest_tags()

        assert session.query(Tag).count() == 2

    def test_tag_text_preserved(self, monkeypatch, session):
        self._seed_prerequisites(monkeypatch)
        monkeypatch.setattr(di, "load_tags_csv", lambda: SAMPLE_TAGS_DF)
        di.ingest_tags()

        tag = session.query(Tag).filter_by(user_id=1, movie_id=1).one()
        assert tag.tag == "funny"

    def test_tag_timestamp_converted(self, monkeypatch, session):
        self._seed_prerequisites(monkeypatch)
        monkeypatch.setattr(di, "load_tags_csv", lambda: SAMPLE_TAGS_DF)
        di.ingest_tags()

        tag = session.query(Tag).filter_by(user_id=1, movie_id=1).one()
        # SQLite strips timezone info on storage; compare the naive datetime value
        expected = datetime.fromtimestamp(1445714994, tz=timezone.utc).replace(tzinfo=None)
        assert tag.tagged_at.replace(tzinfo=None) == expected

    def test_all_tag_user_movie_pairs(self, monkeypatch, session):
        self._seed_prerequisites(monkeypatch)
        monkeypatch.setattr(di, "load_tags_csv", lambda: SAMPLE_TAGS_DF)
        di.ingest_tags()

        pairs = {(t.user_id, t.movie_id) for t in session.query(Tag).all()}
        assert pairs == {(1, 1), (2, 2)}

    def test_autoincrement_ids_assigned(self, monkeypatch, session):
        """Each Tag row must get a non-null auto-incremented primary key."""
        self._seed_prerequisites(monkeypatch)
        monkeypatch.setattr(di, "load_tags_csv", lambda: SAMPLE_TAGS_DF)
        di.ingest_tags()

        for tag in session.query(Tag).all():
            assert tag.id is not None

    def test_multiple_tags_same_user_movie(self, monkeypatch, session):
        """Multiple tags on the same (user, movie) pair are all stored."""
        self._seed_prerequisites(monkeypatch)
        df = pd.DataFrame(
            {
                "userId": [1, 1],
                "movieId": [1, 1],
                "tag": ["funny", "classic"],
                "timestamp": [1445714994, 1445714995],
            }
        )
        monkeypatch.setattr(di, "load_tags_csv", lambda: df)
        di.ingest_tags()

        tags = session.query(Tag).filter_by(user_id=1, movie_id=1).all()
        assert len(tags) == 2
        assert {t.tag for t in tags} == {"funny", "classic"}


# ─────────────────────────────────────────────────────────────────────────────
# Tests: ingest_links
# ─────────────────────────────────────────────────────────────────────────────

class TestIngestLinks:
    def test_correct_count(self, monkeypatch, session):
        _seed_movies(monkeypatch)
        monkeypatch.setattr(di, "load_links_csv", lambda: SAMPLE_LINKS_DF)
        di.ingest_links()

        assert session.query(Link).count() == 3

    def test_imdb_id_correct(self, monkeypatch, session):
        _seed_movies(monkeypatch)
        monkeypatch.setattr(di, "load_links_csv", lambda: SAMPLE_LINKS_DF)
        di.ingest_links()

        link = session.query(Link).filter_by(movie_id=1).one()
        assert link.imdb_id == 114709

    def test_tmdb_id_correct(self, monkeypatch, session):
        _seed_movies(monkeypatch)
        monkeypatch.setattr(di, "load_links_csv", lambda: SAMPLE_LINKS_DF)
        di.ingest_links()

        link = session.query(Link).filter_by(movie_id=1).one()
        assert link.tmdb_id == 862

    def test_all_movie_links_present(self, monkeypatch, session):
        _seed_movies(monkeypatch)
        monkeypatch.setattr(di, "load_links_csv", lambda: SAMPLE_LINKS_DF)
        di.ingest_links()

        movie_ids = {lnk.movie_id for lnk in session.query(Link).all()}
        assert movie_ids == {1, 2, 3}

    def test_link_values_for_each_movie(self, monkeypatch, session):
        _seed_movies(monkeypatch)
        monkeypatch.setattr(di, "load_links_csv", lambda: SAMPLE_LINKS_DF)
        di.ingest_links()

        expected = {
            1: (114709, 862),
            2: (113497, 8844),
            3: (113228, 15602),
        }
        for link in session.query(Link).all():
            imdb, tmdb = expected[link.movie_id]
            assert link.imdb_id == imdb
            assert link.tmdb_id == tmdb


# ─────────────────────────────────────────────────────────────────────────────
# Tests: ingest_data (full integration)
# ─────────────────────────────────────────────────────────────────────────────

class TestIngestData:
    """
    End-to-end test of the top-level ingest_data() orchestrator.
    All six CSV loaders are patched with sample DataFrames and then
    ingest_data() is called once – verifying that every table is populated
    in the correct order (FK dependencies respected).
    """

    def _patch_all_csv(self, monkeypatch):
        monkeypatch.setattr(di, "load_movies_csv", lambda: SAMPLE_MOVIES_DF)
        monkeypatch.setattr(di, "load_ratings_csv", lambda: SAMPLE_RATINGS_DF)
        monkeypatch.setattr(di, "load_tags_csv", lambda: SAMPLE_TAGS_DF)
        monkeypatch.setattr(di, "load_links_csv", lambda: SAMPLE_LINKS_DF)

    def test_users_table_populated(self, monkeypatch, session):
        self._patch_all_csv(monkeypatch)
        di.ingest_data()

        assert session.query(User).count() == 2

    def test_movies_table_populated(self, monkeypatch, session):
        self._patch_all_csv(monkeypatch)
        di.ingest_data()

        assert session.query(Movie).count() == 3

    def test_genres_table_populated(self, monkeypatch, session):
        self._patch_all_csv(monkeypatch)
        di.ingest_data()

        # movie 1: 5 genres, movie 2: 3 genres, movie 3: skipped
        assert session.query(Genre).count() == 8

    def test_ratings_table_populated(self, monkeypatch, session):
        self._patch_all_csv(monkeypatch)
        di.ingest_data()

        assert session.query(Rating).count() == 3

    def test_tags_table_populated(self, monkeypatch, session):
        self._patch_all_csv(monkeypatch)
        di.ingest_data()

        assert session.query(Tag).count() == 2

    def test_links_table_populated(self, monkeypatch, session):
        self._patch_all_csv(monkeypatch)
        di.ingest_data()

        assert session.query(Link).count() == 3

    def test_all_tables_populated_in_one_call(self, monkeypatch, session):
        """Single convenience assertion: no table is left empty after ingest_data."""
        self._patch_all_csv(monkeypatch)
        di.ingest_data()

        assert session.query(User).count() > 0
        assert session.query(Movie).count() > 0
        assert session.query(Genre).count() > 0
        assert session.query(Rating).count() > 0
        assert session.query(Tag).count() > 0
        assert session.query(Link).count() > 0

    def test_movie_titles_cleaned(self, monkeypatch, session):
        """Smoke-check that ingest_data also cleans movie titles."""
        self._patch_all_csv(monkeypatch)
        di.ingest_data()

        toy_story = session.query(Movie).filter_by(movie_id=1).one()
        assert toy_story.title == "Toy Story"
        assert toy_story.release_year == 1995

    def test_rating_timestamps_are_datetimes(self, monkeypatch, session):
        self._patch_all_csv(monkeypatch)
        di.ingest_data()

        for r in session.query(Rating).all():
            assert isinstance(r.rated_at, datetime)

    def test_tag_timestamps_are_datetimes(self, monkeypatch, session):
        self._patch_all_csv(monkeypatch)
        di.ingest_data()

        for t in session.query(Tag).all():
            assert isinstance(t.tagged_at, datetime)

    def test_foreign_key_integrity_ratings(self, monkeypatch, session):
        """Every Rating references a real User and a real Movie."""
        self._patch_all_csv(monkeypatch)
        di.ingest_data()

        user_ids = {u.user_id for u in session.query(User).all()}
        movie_ids = {m.movie_id for m in session.query(Movie).all()}

        for r in session.query(Rating).all():
            assert r.user_id in user_ids
            assert r.movie_id in movie_ids

    def test_foreign_key_integrity_tags(self, monkeypatch, session):
        """Every Tag references a real User and a real Movie."""
        self._patch_all_csv(monkeypatch)
        di.ingest_data()

        user_ids = {u.user_id for u in session.query(User).all()}
        movie_ids = {m.movie_id for m in session.query(Movie).all()}

        for t in session.query(Tag).all():
            assert t.user_id in user_ids
            assert t.movie_id in movie_ids

    def test_foreign_key_integrity_genres(self, monkeypatch, session):
        """Every Genre references a real Movie."""
        self._patch_all_csv(monkeypatch)
        di.ingest_data()

        movie_ids = {m.movie_id for m in session.query(Movie).all()}
        for g in session.query(Genre).all():
            assert g.movie_id in movie_ids

    def test_foreign_key_integrity_links(self, monkeypatch, session):
        """Every Link references a real Movie."""
        self._patch_all_csv(monkeypatch)
        di.ingest_data()

        movie_ids = {m.movie_id for m in session.query(Movie).all()}
        for lnk in session.query(Link).all():
            assert lnk.movie_id in movie_ids


# ─────────────────────────────────────────────────────────────────────────────
# Tests: edge cases / data quality
# ─────────────────────────────────────────────────────────────────────────────

class TestEdgeCases:
    def test_ingest_movies_with_extra_spaces_in_title(self, monkeypatch, session):
        """Titles with leading/trailing whitespace are stripped."""
        df = pd.DataFrame(
            {
                "movieId": [50],
                "title": ["  Spaced Title (2005)  "],
                "genres": ["Drama"],
            }
        )
        monkeypatch.setattr(di, "load_movies_csv", lambda: df)
        di.ingest_movies()

        movie = session.query(Movie).filter_by(movie_id=50).one()
        assert movie.title == "Spaced Title"
        assert movie.release_year == 2005

    def test_ingest_genres_whitespace_trimmed(self, monkeypatch, session):
        """Genre names with surrounding spaces are trimmed."""
        df = pd.DataFrame(
            {
                "movieId": [60],
                "title": ["Trimmed (2010)"],
                "genres": [" Action | Drama "],
            }
        )
        monkeypatch.setattr(di, "load_movies_csv", lambda: df)
        di.ingest_movies()
        di.ingest_genres()

        genre_names = {g.genre for g in session.query(Genre).filter_by(movie_id=60).all()}
        assert genre_names == {"Action", "Drama"}

    def test_ingest_data_with_large_sample(self, monkeypatch, session):
        """Stress test: 50 movies, 100 ratings from 10 users, check counts."""
        import numpy as np

        rng = np.random.default_rng(42)
        n_movies = 50
        n_users = 10
        n_ratings = 100

        movies_df = pd.DataFrame(
            {
                "movieId": range(1, n_movies + 1),
                "title": [f"Movie {i} ({2000 + i % 25})" for i in range(1, n_movies + 1)],
                "genres": ["Action|Drama"] * n_movies,
            }
        )
        users = rng.integers(1, n_users + 1, size=n_ratings)
        movie_choices = rng.integers(1, n_movies + 1, size=n_ratings)
        # Build unique (user, movie) pairs to satisfy PK constraint on ratings
        pairs = list({(int(u), int(m)) for u, m in zip(users, movie_choices)})
        ratings_df = pd.DataFrame(
            {
                "userId": [p[0] for p in pairs],
                "movieId": [p[1] for p in pairs],
                "rating": [float(rng.integers(1, 6)) for _ in pairs],
                "timestamp": [964982703 + i for i in range(len(pairs))],
            }
        )
        tags_df = pd.DataFrame(
            {
                "userId": [pairs[0][0]],
                "movieId": [pairs[0][1]],
                "tag": ["test-tag"],
                "timestamp": [1445714994],
            }
        )
        links_df = pd.DataFrame(
            {
                "movieId": range(1, n_movies + 1),
                "imdbId": range(100000, 100000 + n_movies),
                "tmdbId": range(200, 200 + n_movies),
            }
        )

        monkeypatch.setattr(di, "load_movies_csv", lambda: movies_df)
        monkeypatch.setattr(di, "load_ratings_csv", lambda: ratings_df)
        monkeypatch.setattr(di, "load_tags_csv", lambda: tags_df)
        monkeypatch.setattr(di, "load_links_csv", lambda: links_df)

        di.ingest_data()

        assert session.query(Movie).count() == n_movies
        assert session.query(User).count() == len({p[0] for p in pairs})
        assert session.query(Rating).count() == len(pairs)
        assert session.query(Tag).count() == 1
        assert session.query(Link).count() == n_movies
        # 2 genres per movie
        assert session.query(Genre).count() == n_movies * 2


# ─────────────────────────────────────────────────────────────────────────────
# Tests: rerun safety
# ─────────────────────────────────────────────────────────────────────────────

class TestRerunSafety:
    """
    Verify that calling ingest_data() a second time produces exactly the same
    DB state as calling it once — no duplicate rows, no constraint errors.
    """

    def _patch_all_csv(self, monkeypatch):
        monkeypatch.setattr(di, "load_movies_csv", lambda: SAMPLE_MOVIES_DF)
        monkeypatch.setattr(di, "load_ratings_csv", lambda: SAMPLE_RATINGS_DF)
        monkeypatch.setattr(di, "load_tags_csv", lambda: SAMPLE_TAGS_DF)
        monkeypatch.setattr(di, "load_links_csv", lambda: SAMPLE_LINKS_DF)

    def test_double_ingest_does_not_raise(self, monkeypatch, session):
        """Running ingest_data() twice must not raise any exception."""
        self._patch_all_csv(monkeypatch)
        di.ingest_data()
        di.ingest_data()  # should not raise

    def test_double_ingest_user_count(self, monkeypatch, session):
        self._patch_all_csv(monkeypatch)
        di.ingest_data()
        di.ingest_data()
        assert session.query(User).count() == 2

    def test_double_ingest_movie_count(self, monkeypatch, session):
        self._patch_all_csv(monkeypatch)
        di.ingest_data()
        di.ingest_data()
        assert session.query(Movie).count() == 3

    def test_double_ingest_genre_count(self, monkeypatch, session):
        self._patch_all_csv(monkeypatch)
        di.ingest_data()
        di.ingest_data()
        assert session.query(Genre).count() == 8

    def test_double_ingest_rating_count(self, monkeypatch, session):
        self._patch_all_csv(monkeypatch)
        di.ingest_data()
        di.ingest_data()
        assert session.query(Rating).count() == 3

    def test_double_ingest_tag_count(self, monkeypatch, session):
        self._patch_all_csv(monkeypatch)
        di.ingest_data()
        di.ingest_data()
        assert session.query(Tag).count() == 2

    def test_double_ingest_link_count(self, monkeypatch, session):
        self._patch_all_csv(monkeypatch)
        di.ingest_data()
        di.ingest_data()
        assert session.query(Link).count() == 3

    def test_ingest_data_returns_count_dict(self, monkeypatch):
        """ingest_data() must return a dict with a count for every table."""
        self._patch_all_csv(monkeypatch)
        counts = di.ingest_data()
        assert isinstance(counts, dict)
        for key in ("users", "movies", "genres", "ratings", "tags", "links"):
            assert key in counts
            assert isinstance(counts[key], int)

    def test_ingest_data_returned_counts_match_db(self, monkeypatch, session):
        """Returned counts must match actual row counts in the DB."""
        self._patch_all_csv(monkeypatch)
        counts = di.ingest_data()
        assert counts["users"]   == session.query(User).count()
        assert counts["movies"]  == session.query(Movie).count()
        assert counts["ratings"] == session.query(Rating).count()
        assert counts["tags"]    == session.query(Tag).count()
        assert counts["links"]   == session.query(Link).count()


# ─────────────────────────────────────────────────────────────────────────────
# Tests: nullable link IDs
# ─────────────────────────────────────────────────────────────────────────────

class TestNullableLinkIds:
    """
    Verify that ingest_links() handles missing (NaN) imdbId / tmdbId values
    without raising and stores None in the DB.
    """

    def _seed_movie(self, monkeypatch, movie_id: int):
        df = pd.DataFrame(
            {"movieId": [movie_id], "title": [f"Movie {movie_id} (2000)"], "genres": ["Drama"]}
        )
        monkeypatch.setattr(di, "load_movies_csv", lambda: df)
        di.ingest_movies()

    def test_missing_tmdb_id_does_not_raise(self, monkeypatch, session):
        self._seed_movie(monkeypatch, 1)
        df = pd.DataFrame(
            {"movieId": [1], "imdbId": [114709], "tmdbId": [float("nan")]}
        )
        monkeypatch.setattr(di, "load_links_csv", lambda: df)
        di.ingest_links()  # must not raise

    def test_missing_tmdb_id_stored_as_none(self, monkeypatch, session):
        self._seed_movie(monkeypatch, 1)
        df = pd.DataFrame(
            {"movieId": [1], "imdbId": [114709], "tmdbId": [float("nan")]}
        )
        monkeypatch.setattr(di, "load_links_csv", lambda: df)
        di.ingest_links()

        link = session.query(Link).filter_by(movie_id=1).one()
        assert link.imdb_id == 114709
        assert link.tmdb_id is None

    def test_missing_imdb_id_stored_as_none(self, monkeypatch, session):
        self._seed_movie(monkeypatch, 2)
        df = pd.DataFrame(
            {"movieId": [2], "imdbId": [float("nan")], "tmdbId": [8844]}
        )
        monkeypatch.setattr(di, "load_links_csv", lambda: df)
        di.ingest_links()

        link = session.query(Link).filter_by(movie_id=2).one()
        assert link.imdb_id is None
        assert link.tmdb_id == 8844

    def test_both_ids_missing_stored_as_none(self, monkeypatch, session):
        self._seed_movie(monkeypatch, 3)
        df = pd.DataFrame(
            {"movieId": [3], "imdbId": [float("nan")], "tmdbId": [float("nan")]}
        )
        monkeypatch.setattr(di, "load_links_csv", lambda: df)
        di.ingest_links()

        link = session.query(Link).filter_by(movie_id=3).one()
        assert link.imdb_id is None
        assert link.tmdb_id is None

    def test_normal_ids_still_stored_correctly(self, monkeypatch, session):
        """Non-NaN IDs must still be stored as integers."""
        self._seed_movie(monkeypatch, 4)
        df = pd.DataFrame(
            {"movieId": [4], "imdbId": [999], "tmdbId": [888]}
        )
        monkeypatch.setattr(di, "load_links_csv", lambda: df)
        di.ingest_links()

        link = session.query(Link).filter_by(movie_id=4).one()
        assert link.imdb_id == 999
        assert link.tmdb_id == 888
