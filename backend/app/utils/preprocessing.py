import pandas as pd
from db import get_db
import data.models as models

# load

# dedupe
# range filter
# support filters

# get stats
# save stats
# get centered ratings

# build lookup dicts for movies, users, genres
# return the data for all that


# Return:
# df after the processing 
# user_to_items
# item_to_users
# global_mean 

#all this is for ratings btw as that is how recommendations are made for this proj

MIN_USER_RATINGS = 5
MIN_ITEM_RATINGS = 5
RATING_MIN = 0.5
RATING_MAX = 5.0



# LOAD

def load_ratings() -> pd.DataFrame:
    db = get_db()
    rows = db.query(models.Rating).all()
    db.close()
    
    ratings_info = []
    for r in rows:
        row_data = {
            "user_id" : r.user_id,
            "movie_id" : r.movie_id,
            "rating" : r.rating,
            "rated_at" : r.rated_at,
        }
        ratings_info.append(row_data)
        
    return pd.DataFrame(ratings_info)
        
        
        
        
# clean up

def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    deduped = df.sort_values("rated_at").drop_duplicates(subset = ["user_id", "movie_id"], keep = "last").reset_index(drop = True)
    return deduped

def filter_rating_range(df: pd.DataFrame) -> pd.DataFrame:
    filtered = df[df["rating"].between(RATING_MIN, RATING_MAX)].reset_index(drop = True)
    return filtered

