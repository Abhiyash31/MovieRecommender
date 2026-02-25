"""
Tests for API endpoints defined in:
  app/main.py                  → GET /api/health
  app/routes/neighbors.py      → GET /api/users/{user_id}/neighbors
                                  GET /api/items/{movie_id}/neighbors
  app/routes/recommendations.py → GET /api/recommendations/{user_id}
                                   GET /api/recommendations/{user_id}/compare

Strategy
--------
* conftest.py already adds backend/app to sys.path (data.models, utils.*, db all importable).
* This file additionally inserts backend/ into sys.path so `from app.main import app` works.
* FastAPI TestClient is used for all HTTP requests.
* Neighbor endpoints use an in-memory SQLite engine (StaticPool) with monkeypatched get_db.
* Recommendation endpoints monkeypatch recommend_user_cf / recommend_item_cf directly in
  the route module — the HTTP layer is tested independently of the recommendation math.
* Health endpoint requires no patching at all.

Run from the backend/ directory:
    pytest tests/test_api.py -v
"""

import sys
from pathlib import Path

# conftest.py adds backend/app; we also need backend/ so that
# `from app.main import app` can resolve the `app` package.
_BACKEND_DIR = Path(__file__).parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

import pytest
from datetime import datetime, timezone

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.main import app
import app.routes.neighbors as neighbors_route
import app.routes.recommendations as recs_route

import data.models as models
from data.models import Base, User, Movie, UserNeighbor, ItemNeighbor, ItemStat, UserStat, Rating

client = TestClient(app)

FIXED_DT = datetime(2020, 1, 1, tzinfo=timezone.utc)


# ─────────────────────────────────────────────────────────────────────────────
# Engine / session / cleanup fixtures  (shared by neighbor endpoint tests)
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
def patch_neighbors_db(monkeypatch, test_engine):
    """
    Replace get_db in neighbors_route with a factory that returns
    sessions from the shared in-memory test engine.
    """
    TestSession = sessionmaker(bind=test_engine)
    monkeypatch.setattr(neighbors_route, "get_db", lambda: TestSession())


# ─────────────────────────────────────────────────────────────────────────────
# Small helper constructors
# ─────────────────────────────────────────────────────────────────────────────

def _user(uid):
    return User(user_id=uid)

def _movie(mid):
    return Movie(movie_id=mid, title=f"Movie {mid}")

def _user_neighbor(uid, nid, sim, rank, overlap=5):
    return UserNeighbor(user_id=uid, neighbor_user_id=nid, similarity=sim,
                        overlap_count=overlap, rank=rank)

def _item_neighbor(mid, nmid, sim, rank, overlap=5):
    return ItemNeighbor(movie_id=mid, neighbor_movie_id=nmid, similarity=sim,
                        overlap_count=overlap, rank=rank)

def _item_stat(mid, mean, count=10, std=1.0):
    return ItemStat(movie_id=mid, mean_rating=mean, rating_count=count, std_rating=std)

def _user_stat(uid, mean, count=10, std=1.0):
    return UserStat(user_id=uid, mean_rating=mean, rating_count=count, std_rating=std)

def _rating(uid, mid, r):
    return Rating(user_id=uid, movie_id=mid, rating=r, rated_at=FIXED_DT)

def _seed(session, *obj_lists):
    """Insert all object lists in FK-safe order and commit."""
    for objs in obj_lists:
        for obj in objs:
            session.add(obj)
    session.commit()


# ─────────────────────────────────────────────────────────────────────────────
# 1. Health endpoint
# ─────────────────────────────────────────────────────────────────────────────

class TestHealthEndpoint:

    def test_returns_200(self):
        response = client.get("/api/health")
        assert response.status_code == 200

    def test_returns_status_ok(self):
        response = client.get("/api/health")
        assert response.json() == {"status": "ok"}

    def test_content_type_is_json(self):
        response = client.get("/api/health")
        assert "application/json" in response.headers["content-type"]


# ─────────────────────────────────────────────────────────────────────────────
# 2. GET /api/users/{user_id}/neighbors
# ─────────────────────────────────────────────────────────────────────────────

class TestUserNeighborsEndpoint:

    def test_returns_200_with_data(self, session, patch_neighbors_db):
        _seed(session, [_user(1), _user(2)], [_user_neighbor(1, 2, 0.8, rank=1)])
        response = client.get("/api/users/1/neighbors")
        assert response.status_code == 200

    def test_response_contains_user_id(self, session, patch_neighbors_db):
        _seed(session, [_user(1), _user(2)], [_user_neighbor(1, 2, 0.8, rank=1)])
        data = client.get("/api/users/1/neighbors").json()
        assert data["user_id"] == 1

    def test_response_contains_neighbors_list(self, session, patch_neighbors_db):
        _seed(session, [_user(1), _user(2)], [_user_neighbor(1, 2, 0.8, rank=1)])
        data = client.get("/api/users/1/neighbors").json()
        assert "neighbors" in data
        assert isinstance(data["neighbors"], list)

    def test_neighbor_entry_has_correct_fields(self, session, patch_neighbors_db):
        _seed(session, [_user(1), _user(2)], [_user_neighbor(1, 2, 0.8, rank=1)])
        data = client.get("/api/users/1/neighbors").json()
        neighbor = data["neighbors"][0]
        assert set(neighbor.keys()) == {"neighbor_user_id", "similarity", "overlap_count", "rank"}

    def test_neighbor_values_correct(self, session, patch_neighbors_db):
        _seed(session, [_user(1), _user(2)], [_user_neighbor(1, 2, 0.8, rank=1, overlap=7)])
        data = client.get("/api/users/1/neighbors").json()
        n = data["neighbors"][0]
        assert n["neighbor_user_id"] == 2
        assert n["similarity"] == pytest.approx(0.8)
        assert n["overlap_count"] == 7
        assert n["rank"] == 1

    def test_unknown_user_returns_404(self, session, patch_neighbors_db):
        response = client.get("/api/users/9999/neighbors")
        assert response.status_code == 404

    def test_neighbors_ordered_by_rank_asc(self, session, patch_neighbors_db):
        _seed(session,
              [_user(1), _user(2), _user(3)],
              [_user_neighbor(1, 3, 0.5, rank=2),
               _user_neighbor(1, 2, 0.9, rank=1)])
        data = client.get("/api/users/1/neighbors").json()
        ranks = [n["rank"] for n in data["neighbors"]]
        assert ranks == sorted(ranks)

    def test_limit_param_caps_returned_count(self, session, patch_neighbors_db):
        _seed(session,
              [_user(1), _user(2), _user(3), _user(4)],
              [_user_neighbor(1, 2, 0.9, rank=1),
               _user_neighbor(1, 3, 0.7, rank=2),
               _user_neighbor(1, 4, 0.5, rank=3)])
        data = client.get("/api/users/1/neighbors?limit=1").json()
        assert len(data["neighbors"]) == 1

    def test_non_integer_user_id_returns_422(self):
        response = client.get("/api/users/abc/neighbors")
        assert response.status_code == 422


# ─────────────────────────────────────────────────────────────────────────────
# 3. GET /api/items/{movie_id}/neighbors
# ─────────────────────────────────────────────────────────────────────────────

class TestItemNeighborsEndpoint:

    def test_returns_200_with_data(self, session, patch_neighbors_db):
        _seed(session, [_movie(101), _movie(102)], [_item_neighbor(101, 102, 0.7, rank=1)])
        response = client.get("/api/items/101/neighbors")
        assert response.status_code == 200

    def test_response_contains_movie_id(self, session, patch_neighbors_db):
        _seed(session, [_movie(101), _movie(102)], [_item_neighbor(101, 102, 0.7, rank=1)])
        data = client.get("/api/items/101/neighbors").json()
        assert data["movie_id"] == 101

    def test_response_contains_neighbors_list(self, session, patch_neighbors_db):
        _seed(session, [_movie(101), _movie(102)], [_item_neighbor(101, 102, 0.7, rank=1)])
        data = client.get("/api/items/101/neighbors").json()
        assert "neighbors" in data
        assert isinstance(data["neighbors"], list)

    def test_neighbor_entry_has_correct_fields(self, session, patch_neighbors_db):
        _seed(session, [_movie(101), _movie(102)], [_item_neighbor(101, 102, 0.7, rank=1)])
        data = client.get("/api/items/101/neighbors").json()
        neighbor = data["neighbors"][0]
        assert set(neighbor.keys()) == {"neighbor_movie_id", "similarity", "overlap_count", "rank"}

    def test_neighbor_values_correct(self, session, patch_neighbors_db):
        _seed(session, [_movie(101), _movie(102)], [_item_neighbor(101, 102, 0.7, rank=1, overlap=8)])
        data = client.get("/api/items/101/neighbors").json()
        n = data["neighbors"][0]
        assert n["neighbor_movie_id"] == 102
        assert n["similarity"] == pytest.approx(0.7)
        assert n["overlap_count"] == 8
        assert n["rank"] == 1

    def test_unknown_movie_returns_404(self, session, patch_neighbors_db):
        response = client.get("/api/items/9999/neighbors")
        assert response.status_code == 404

    def test_neighbors_ordered_by_rank_asc(self, session, patch_neighbors_db):
        _seed(session,
              [_movie(101), _movie(102), _movie(103)],
              [_item_neighbor(101, 103, 0.5, rank=2),
               _item_neighbor(101, 102, 0.9, rank=1)])
        data = client.get("/api/items/101/neighbors").json()
        ranks = [n["rank"] for n in data["neighbors"]]
        assert ranks == sorted(ranks)

    def test_limit_param_caps_returned_count(self, session, patch_neighbors_db):
        _seed(session,
              [_movie(101), _movie(102), _movie(103), _movie(104)],
              [_item_neighbor(101, 102, 0.9, rank=1),
               _item_neighbor(101, 103, 0.7, rank=2),
               _item_neighbor(101, 104, 0.5, rank=3)])
        data = client.get("/api/items/101/neighbors?limit=1").json()
        assert len(data["neighbors"]) == 1

    def test_non_integer_movie_id_returns_422(self):
        response = client.get("/api/items/abc/neighbors")
        assert response.status_code == 422


# ─────────────────────────────────────────────────────────────────────────────
# Shared mock data for recommendation tests
# ─────────────────────────────────────────────────────────────────────────────

_SAMPLE_REC = [{"movie_id": 101, "score": 4.5, "reason": "user_cf"}]
_USER_REC = [{"movie_id": 101, "score": 4.5, "reason": "user_cf"}]
_ITEM_REC = [{"movie_id": 102, "score": 4.0, "reason": "item_cf"}]


# ─────────────────────────────────────────────────────────────────────────────
# 4. GET /api/recommendations/{user_id}
# ─────────────────────────────────────────────────────────────────────────────

class TestRecommendationsEndpoint:

    def test_user_algorithm_returns_200(self, monkeypatch):
        monkeypatch.setattr(recs_route, "recommend_user_cf", lambda uid, limit: _SAMPLE_REC)
        response = client.get("/api/recommendations/1?algorithm=user")
        assert response.status_code == 200

    def test_item_algorithm_returns_200(self, monkeypatch):
        monkeypatch.setattr(recs_route, "recommend_item_cf", lambda uid, limit: _SAMPLE_REC)
        response = client.get("/api/recommendations/1?algorithm=item")
        assert response.status_code == 200

    def test_response_contains_user_id(self, monkeypatch):
        monkeypatch.setattr(recs_route, "recommend_user_cf", lambda uid, limit: _SAMPLE_REC)
        data = client.get("/api/recommendations/1").json()
        assert data["user_id"] == 1

    def test_response_contains_algorithm_field(self, monkeypatch):
        monkeypatch.setattr(recs_route, "recommend_user_cf", lambda uid, limit: _SAMPLE_REC)
        data = client.get("/api/recommendations/1?algorithm=user").json()
        assert data["algorithm"] == "user"

    def test_response_contains_recommendations_list(self, monkeypatch):
        monkeypatch.setattr(recs_route, "recommend_user_cf", lambda uid, limit: _SAMPLE_REC)
        data = client.get("/api/recommendations/1").json()
        assert "recommendations" in data
        assert isinstance(data["recommendations"], list)

    def test_recommendation_entry_has_required_keys(self, monkeypatch):
        monkeypatch.setattr(recs_route, "recommend_user_cf", lambda uid, limit: _SAMPLE_REC)
        data = client.get("/api/recommendations/1").json()
        rec = data["recommendations"][0]
        assert set(rec.keys()) == {"movie_id", "score", "reason"}

    def test_default_algorithm_calls_user_cf(self, monkeypatch):
        """No algorithm param → defaults to 'user' → recommend_user_cf must be called."""
        called = {}
        def fake_user_cf(uid, limit):
            called["invoked"] = True
            return _SAMPLE_REC
        monkeypatch.setattr(recs_route, "recommend_user_cf", fake_user_cf)
        client.get("/api/recommendations/1")
        assert called.get("invoked") is True

    def test_item_algorithm_calls_item_cf(self, monkeypatch):
        called = {}
        def fake_item_cf(uid, limit):
            called["invoked"] = True
            return _SAMPLE_REC
        monkeypatch.setattr(recs_route, "recommend_item_cf", fake_item_cf)
        client.get("/api/recommendations/1?algorithm=item")
        assert called.get("invoked") is True

    def test_invalid_algorithm_returns_400(self):
        response = client.get("/api/recommendations/1?algorithm=bad")
        assert response.status_code == 400

    def test_non_integer_user_id_returns_422(self):
        response = client.get("/api/recommendations/abc")
        assert response.status_code == 422

    def test_limit_param_forwarded_to_cf_function(self, monkeypatch):
        seen = {}
        def fake_cf(uid, limit):
            seen["limit"] = limit
            return _SAMPLE_REC
        monkeypatch.setattr(recs_route, "recommend_user_cf", fake_cf)
        client.get("/api/recommendations/1?limit=5")
        assert seen["limit"] == 5

    def test_user_id_forwarded_to_cf_function(self, monkeypatch):
        seen = {}
        def fake_cf(uid, limit):
            seen["uid"] = uid
            return _SAMPLE_REC
        monkeypatch.setattr(recs_route, "recommend_user_cf", fake_cf)
        client.get("/api/recommendations/42")
        assert seen["uid"] == 42

    def test_algorithm_field_reflects_item_when_specified(self, monkeypatch):
        monkeypatch.setattr(recs_route, "recommend_item_cf", lambda uid, limit: _SAMPLE_REC)
        data = client.get("/api/recommendations/1?algorithm=item").json()
        assert data["algorithm"] == "item"


# ─────────────────────────────────────────────────────────────────────────────
# 5. GET /api/recommendations/{user_id}/compare
# ─────────────────────────────────────────────────────────────────────────────

class TestCompareRecommendationsEndpoint:

    def test_returns_200(self, monkeypatch):
        monkeypatch.setattr(recs_route, "recommend_user_cf", lambda uid, limit: _USER_REC)
        monkeypatch.setattr(recs_route, "recommend_item_cf", lambda uid, limit: _ITEM_REC)
        response = client.get("/api/recommendations/1/compare")
        assert response.status_code == 200

    def test_response_contains_user_id(self, monkeypatch):
        monkeypatch.setattr(recs_route, "recommend_user_cf", lambda uid, limit: _USER_REC)
        monkeypatch.setattr(recs_route, "recommend_item_cf", lambda uid, limit: _ITEM_REC)
        data = client.get("/api/recommendations/1/compare").json()
        assert data["user_id"] == 1

    def test_response_contains_user_cf_key(self, monkeypatch):
        monkeypatch.setattr(recs_route, "recommend_user_cf", lambda uid, limit: _USER_REC)
        monkeypatch.setattr(recs_route, "recommend_item_cf", lambda uid, limit: _ITEM_REC)
        data = client.get("/api/recommendations/1/compare").json()
        assert "user_cf" in data

    def test_response_contains_item_cf_key(self, monkeypatch):
        monkeypatch.setattr(recs_route, "recommend_user_cf", lambda uid, limit: _USER_REC)
        monkeypatch.setattr(recs_route, "recommend_item_cf", lambda uid, limit: _ITEM_REC)
        data = client.get("/api/recommendations/1/compare").json()
        assert "item_cf" in data

    def test_both_cf_keys_are_lists(self, monkeypatch):
        monkeypatch.setattr(recs_route, "recommend_user_cf", lambda uid, limit: _USER_REC)
        monkeypatch.setattr(recs_route, "recommend_item_cf", lambda uid, limit: _ITEM_REC)
        data = client.get("/api/recommendations/1/compare").json()
        assert isinstance(data["user_cf"], list)
        assert isinstance(data["item_cf"], list)

    def test_user_cf_content_matches_mock(self, monkeypatch):
        monkeypatch.setattr(recs_route, "recommend_user_cf", lambda uid, limit: _USER_REC)
        monkeypatch.setattr(recs_route, "recommend_item_cf", lambda uid, limit: _ITEM_REC)
        data = client.get("/api/recommendations/1/compare").json()
        assert data["user_cf"][0]["movie_id"] == 101

    def test_item_cf_content_matches_mock(self, monkeypatch):
        monkeypatch.setattr(recs_route, "recommend_user_cf", lambda uid, limit: _USER_REC)
        monkeypatch.setattr(recs_route, "recommend_item_cf", lambda uid, limit: _ITEM_REC)
        data = client.get("/api/recommendations/1/compare").json()
        assert data["item_cf"][0]["movie_id"] == 102

    def test_non_integer_user_id_returns_422(self):
        response = client.get("/api/recommendations/abc/compare")
        assert response.status_code == 422

    def test_both_cf_functions_are_called(self, monkeypatch):
        """Compare must invoke both recommend_user_cf and recommend_item_cf."""
        called = set()
        def fake_user_cf(uid, limit):
            called.add("user")
            return _USER_REC
        def fake_item_cf(uid, limit):
            called.add("item")
            return _ITEM_REC
        monkeypatch.setattr(recs_route, "recommend_user_cf", fake_user_cf)
        monkeypatch.setattr(recs_route, "recommend_item_cf", fake_item_cf)
        client.get("/api/recommendations/1/compare")
        assert "user" in called
        assert "item" in called
