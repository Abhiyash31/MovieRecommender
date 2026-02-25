from fastapi import APIRouter, HTTPException
from utils.recommendations import recommend_user_cf, recommend_item_cf

router = APIRouter(prefix = "/api/recommendations", tags = ["recommendations"])

# recommendations come in as: {"movie_id": int, "score": float, "reason": str}
# reason is either "user_cf"/"item_cf" or "popularity_fallback" if cf didnt produce enough results
# returns: {user_id, algorithm, recommendations: [recommendation]}
@router.get("/{user_id}")
def get_recommendations(user_id: int, algorithm: str = "user", limit: int = 10):
    try:
        data = {}        
        
        if algorithm != "user" and algorithm != "item":
            raise HTTPException(status_code = 400, detail = f"Invalid algorithm input: {algorithm}") 
        
        data["user_id"] = user_id
        data["algorithm"] = algorithm
        
        if algorithm == "user":
            data["recommendations"] = recommend_user_cf(user_id, limit)
        else:
            data["recommendations"] = recommend_item_cf(user_id, limit)
            
        return data
        
    except HTTPException:
        raise
    
    except Exception as e:
        raise HTTPException(status_code = 500, detail = f"Failed to get recommendations, {str(e)}")
    


# gets both recommendations and compares them side by side
# returns the above, twice
@router.get("/{user_id}/compare")
def compare_recommendations(user_id: int, limit: int = 10):
    try:
        data = {
            "user_id" : user_id,
            "user_cf" : recommend_user_cf(user_id, limit),
            "item_cf" : recommend_item_cf(user_id, limit)
        }
        
        return data
    
    except HTTPException:
        raise
    
    except Exception as e:
        raise HTTPException(status_code = 500, detail = f"Failed to compare recommendations, {str(e)}")