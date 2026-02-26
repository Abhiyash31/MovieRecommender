from fastapi import APIRouter, HTTPException, Depends
from sqlalchemy import func
from config import settings
from routes.auth import get_current_user
from data.models import Rating, Movie, Genre
from db import get_db

router = APIRouter(prefix = "/api", tags = ["ratings"])


#returns {user_id, total, ratings: {[movie_id, title, release_year, genres, rating, rated_at]}}
@router.get("/users/{user_id}/ratings")
def get_user_ratings(user_id: int, limit: int = 50, offset: int = 0, db = Depends(get_db), current_user = Depends(get_current_user)):
    try:
        if current_user.user_id != user_id:
            raise HTTPException(status_code = 403, detail = f"Invalid authentication of user_id {user_id}")
        
        total = (
            db.query(func.count(Rating.user_id))
            .filter(Rating.user_id == user_id)
            .scalar()
        )
        
        rows = (
            db.query(Rating, Movie)
            .join(Movie, Rating.movie_id == Movie.movie_id)
            .filter(Rating.user_id == user_id)
            .order_by(Rating.rated_at.desc())
            .limit(limit)
            .offset(offset)
            .all()
        )

        ratings_list = []
        for (rating, movie) in rows:
            genres = (
                db.query(Genre.genre)
                .filter(Genre.movie_id == movie.movie_id)
                .all()
            )
            genre_strings = []

            for g in genres:
                genre_strings.append(g.genre)

            ratings_list.append({
                "movie_id" : movie.movie_id,
                "title" : movie.title,
                "release_year" : movie.release_year,
                "genres" : genre_strings,
                "rating" : rating.rating,
                "rated_at" : rating.rated_at,
            })
            
        data = {
            "user_id" : user_id,
            "total" : total,
            "ratings" : ratings_list
        }

        return data

    except HTTPException:
        raise 
    
    except Exception as e:
        raise HTTPException(status_code = 500, detail = f"Failed to get user ratings, error = {str(e)}")