from fastapi import APIRouter, HTTPException, Depends
from routes.auth import get_current_user
from data.models import Movie, Genre, Link
from db import get_db

router = APIRouter(prefix = "/api/movies")



# returns {movie_id, title, release_year, genres: [str], imdb_id, tmdb_id}
@router.get("/{movie_id}")
def get_movie_details(movie_id: int, db = Depends(get_db), current_user = Depends(get_current_user)):
    try:
        
        movie_info = (
            db.query(Movie, Link)
            .join(Link, Movie.movie_id == Link.movie_id)
            .filter(Movie.movie_id == movie_id)
            .first()
        )

        if not movie_info:
            raise HTTPException(status_code = 404, detail = f"Movie {movie_id} not found")

        movie, link = movie_info

        genres = (
            db.query(Genre.genre)
            .filter(Genre.movie_id == movie_id)
            .all()
        )
        
        genre_strings = []
        for g in genres:
            genre_strings.append(g.genre)

        data = {
            "movie_id" : movie_id,
            "title" : movie.title,
            "release_year" : movie.release_year,
            "genres" : genre_strings,
            "imdb_id" : link.imdb_id,
            "tmdb_id" : link.tmdb_id
        }

        return data
        
    except HTTPException:
        raise
    
    except Exception as e:
        raise HTTPException(status_code = 500, detail = f"Failed to get movie details, error = {str(e)}")
    
    
    
    
@router.get("")
def get_movie_bulk(ids: str, db = Depends(get_db), current_user = Depends(get_current_user)):
    try:
        data = []
        
        ids_list = []
        for id in ids.split(","):
            ids_list.append(int(id))
        
        for movie_id in ids_list:
            movie_info = get_movie_details(movie_id, db, current_user)
            data.append(movie_info)
            
        return data
    
    except HTTPException:
        raise
    
    except Exception as e:
        raise HTTPException(status_code = 500, detail = f"Failed to get bulk movie details, error = {str(e)}")