import pandas as pd
import re
from db import init_db, insert_many, reset_all_tables
import data.models as models
from pathlib import Path
from datetime import datetime, timezone
from typing import Optional

YEAR_AT_END = re.compile(r"\s*\((\d{4})\)\s*$")
PROJECT_ROOT = Path(__file__).resolve().parents[3]




##########################################################################################
# HELPERS
##########################################################################################
def load_csv(file_path: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(file_path)
        return df
    
    except Exception as e:
        print(f"Error loading CSV file: {e}")
    
    return pd.DataFrame()


def load_movies_csv() -> pd.DataFrame:
    return load_csv(PROJECT_ROOT / "infra/data/movies.csv")

def load_ratings_csv() -> pd.DataFrame:
    return load_csv(PROJECT_ROOT / "infra/data/ratings.csv")

def load_tags_csv() -> pd.DataFrame:
    return load_csv(PROJECT_ROOT / "infra/data/tags.csv")

def load_links_csv() -> pd.DataFrame:
    return load_csv(PROJECT_ROOT / "infra/data/links.csv")


def convert_to_utc(timestamp: int) -> datetime:
    return datetime.fromtimestamp(int(timestamp), tz = timezone.utc)


def _to_nullable_int(val) -> Optional[int]:
    if pd.isna(val):
        return None
    
    return int(val)


##########################################################################################
# Ingestion
##########################################################################################

def ingest_data() -> dict[str, int]:
    reset_all_tables()

    return {
        "users":   ingest_users(),
        "movies":  ingest_movies(),
        "genres":  ingest_genres(),
        "ratings": ingest_ratings(),
        "tags":    ingest_tags(),
        "links":   ingest_links(),
    }


def ingest_users() -> int:
    ratings_df = load_ratings_csv()
    users = []
    
    unique_ids = ratings_df["userId"].unique()
    
    for uid in unique_ids:
        user = models.User(user_id = int(uid))
        users.append(user)
        
    insert_many(users)
    return len(users)


def ingest_movies() -> int:
    movies_df = load_movies_csv()
    movies = []
    
    for _, row in movies_df.iterrows():
        movie_id = int(row["movieId"])
        raw_title = str(row["title"]).strip()
        
        match = YEAR_AT_END.search(raw_title)
        
        if match:
            release_year = int(match.group(1))
            title = YEAR_AT_END.sub("", raw_title).strip()

        else:
            release_year = None
            title = raw_title

        movie = models.Movie(
            movie_id=movie_id,
            title=title,
            release_year=release_year
        )

        movies.append(movie)

    insert_many(movies)
    return len(movies)


def ingest_genres() -> int:
    movies_df = load_movies_csv()
    genres = []

    for _, row in movies_df.iterrows():
        movie_id = int(row["movieId"])
        genre_names = str(row["genres"]).split("|")

        for name in genre_names:
            if name.strip() == "" or name.strip() == "(no genres listed)":
                continue

            genre = models.Genre(
                movie_id=movie_id,
                genre=name.strip()
            )

            genres.append(genre)

    insert_many(genres)
    return len(genres)


def ingest_ratings() -> int:
    ratings_df = load_ratings_csv()
    ratings = []
    
    for _, row in ratings_df.iterrows():
        user_id = int(row["userId"])
        movie_id = int(row["movieId"])
        rating_val = float(row["rating"])
        
        raw_time = int(row["timestamp"])
        rated_at = convert_to_utc(raw_time)

        rating = models.Rating(
            user_id = user_id,
            movie_id = movie_id,
            rating = rating_val,
            rated_at = rated_at
        )
        
        ratings.append(rating)
        
    insert_many(ratings)
    return len(ratings)


def ingest_tags() -> int:
    tags_df = load_tags_csv()
    tags = []
    
    for _, row in tags_df.iterrows():
        user_id = int(row["userId"])
        movie_id = int(row["movieId"])
        tag_text = str(row["tag"])
        
        raw_time = int(row["timestamp"])
        tagged_at = convert_to_utc(raw_time)
        
        tag = models.Tag(
            user_id = user_id,
            movie_id = movie_id,
            tag = tag_text,
            tagged_at = tagged_at
        )
        
        tags.append(tag)
        
    insert_many(tags)
    return len(tags)


def ingest_links() -> int:
    links_df = load_links_csv()
    links = []
    
    for _, row in links_df.iterrows():
        movie_id = int(row["movieId"])
        imdb_id = _to_nullable_int(row["imdbId"])
        tmdb_id = _to_nullable_int(row["tmdbId"])
        
        link = models.Link(
            movie_id = movie_id,
            imdb_id = imdb_id,
            tmdb_id = tmdb_id
        )
        
        links.append(link)
        
    insert_many(links)
    return len(links)


# so after starting up the overall backend
# be in backend/app/
# then do python -m utils.ingest_data  
# i think
    

if __name__ == "__main__":
    print("db start")
    init_db()
    
    print("ingesting")
    counts = ingest_data()
    
    print("\nIngestion complete:")
    for table, count in counts.items():
        print(f"{table}: {count:,} rows")
