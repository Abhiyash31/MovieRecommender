# MovieRecommender

A full-stack web app that recommends movies using collaborative filtering. Users log in, view the movies they've rated, get personalized recommendations for movies they haven't seen, and discover other users with similar taste.

Built for CSE 482 (Big Data Analysis).

## What it does

- **User-based collaborative filtering** — finds the top-_k_ most similar users and recommends what they liked.
- **Item-based collaborative filtering** — finds movies similar to ones you rated highly.
- **Similar-users discovery** — surfaces other users who share your preferences.
- Login/logout, browse rated movies, and view ranked recommendations.

## Tech stack

- **Backend:** FastAPI, SQLAlchemy, PostgreSQL, NumPy / pandas for the similarity computations
- **Frontend:** React 19, Vite, Tailwind CSS, React Router, Axios
- **Data:** MovieLens `ml-latest-small` (~610 users, ~9,742 movies, ~100,836 ratings)

## Structure

```
backend/    FastAPI service — routes (auth, movies, ratings, recommendations, neighbors)
            and the recommender utils (similarity, recommendations, ingest, evaluation)
frontend/   React + Vite single-page app
infra/      deployment config
_docs/      strategy notes and data documentation
```

## Running locally

Backend:

```bash
cd backend
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Frontend:

```bash
cd frontend
npm install
npm run dev
```

The recommender ingests the MovieLens dataset and precomputes user/item neighbor tables, then serves ranked recommendations through the API.
