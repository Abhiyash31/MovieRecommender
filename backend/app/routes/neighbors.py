from fastapi import APIRouter, HTTPException
import data.models as models
from db import get_db


router = APIRouter(prefix = "/api", tags = ["neighbors"])


# select rows, from user_neighbors, where user_id = user_id, sorted by rank asc, limit to limit
#return user_id, neighbors: {neighbor_user_id, similarity, overlap_count, rank}
@router.get("/users/{user_id}/neighbors")
def get_user_neighbors(user_id: int, limit: int = 40):
    db = None
    
    try:
        db = get_db()
        data = {}
        
        rows = (
            db.query(models.UserNeighbor)
            .filter(models.UserNeighbor.user_id == user_id)
            .order_by(models.UserNeighbor.rank)
            .limit(limit)
            .all()
        )
        
        if not rows:
            raise HTTPException(status_code = 404, detail = f"User with id {user_id} not found in users table")
        
        data["user_id"] = user_id
        data["neighbors"] = []
        
        for r in rows:
            neighbor_data = {
                "neighbor_user_id" : r.neighbor_user_id,
                "similarity" : r.similarity,
                "overlap_count" : r.overlap_count,
                "rank" : r.rank
            }
            data["neighbors"].append(neighbor_data)
            
        return data
            
        
    except HTTPException:
        raise
    
    except Exception as e:
        raise HTTPException(status_code = 500, detail = f"Failed to get user neighbors, {str(e)}")
    
    finally:
        if db is not None:
            db.close()
    
    
    
    
    


# select rows, from item_neighbors, where movie_id = movie_id, sorted by rank asc, limit to limit
#return movie_id, neighbors: {neighbor_movie_id, similarity, overlap_count, rank}
@router.get("/items/{movie_id}/neighbors")
def get_item_neighbors(movie_id: int, limit: int = 40):
    db = None
    
    try:
        db = get_db()
        data = {}
        
        rows = (
            db.query(models.ItemNeighbor)
            .filter(models.ItemNeighbor.movie_id == movie_id)
            .order_by(models.ItemNeighbor.rank)
            .limit(limit)
            .all()
        )
        
        if not rows:
            raise HTTPException(status_code = 404, detail = f"Movie with id {movie_id} not found in movies table")
        
        data["movie_id"] = movie_id
        data["neighbors"] = []
        
        for r in rows:
            neighbor_data = {
                "neighbor_movie_id" : r.neighbor_movie_id,
                "similarity" : r.similarity,
                "overlap_count" : r.overlap_count,
                "rank" : r.rank
            }
            data["neighbors"].append(neighbor_data)
            
        return data
    
        
    
    except HTTPException:
        raise
    
    except Exception as e:
        raise HTTPException(status_code = 500, detail = f"Failed to get item neighbors, {str(e)}")
    
    finally:
        if db is not None:
            db.close()
