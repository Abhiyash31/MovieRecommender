import pandas as pd
from db import get_db, replace_all
import data.models as models
from config import settings

# load

# dedupe
# range filter
# support filters

# get stats
# save stats

# get centered ratings
# build lookup dicts for movies, users, genres

# Return:
# df after the processing
# user_to_items
# item_to_users
# global_mean

#all this is for ratings btw as that is how recommendations are made for this proj

MIN_USER_RATINGS = settings.min_user_ratings
MIN_ITEM_RATINGS = settings.min_item_ratings
RATING_MIN = settings.rating_min
RATING_MAX = settings.rating_max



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


# removes users with fewer then min and just makes 
# sure the data is within the bounds set above
# can change whenever i js puts some default there
def apply_support_filters(df: pd.DataFrame, min_user_ratings: int = MIN_USER_RATINGS, min_item_ratings: int = MIN_ITEM_RATINGS) -> pd.DataFrame:
    while True:
        before = len(df)
        
        user_counts = df.groupby("user_id")["movie_id"].transform("count")
        df = df[user_counts >= min_user_ratings]
        
        item_counts = df.groupby("movie_id")["user_id"].transform("count")
        df = df[item_counts >= min_item_ratings]
        
        df = df.reset_index(drop = True)
        if len(df) == before:
            break
        
    return df



#stats 

#returns df with stats tables cols
# and global mean
def compute_stats(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    user_df_pipeline = df.groupby("user_id")["rating"].agg(rating_count = "count", mean_rating = "mean", std_rating = "std").fillna({"std_rating" : 0.0}).reset_index()
    item_df_pipeline = df.groupby("movie_id")["rating"].agg(rating_count = "count", mean_rating = "mean", std_rating = "std").fillna({"std_rating" : 0.0}).reset_index()
    
    user_stats_df = (user_df_pipeline)
    item_stats_df = (item_df_pipeline)
    global_mean = float(df["rating"].mean())
    
    return user_stats_df, item_stats_df, global_mean


# send stats to db
# clears first tho for preprocessing
def save_stats(user_stats_df: pd.DataFrame, item_stats_df: pd.DataFrame) -> None:    
    users = []
    for row in user_stats_df.itertuples(index = False):
        user = models.UserStat(
            user_id = int(row.user_id),
            rating_count = int(row.rating_count),
            mean_rating = float(row.mean_rating),
            std_rating = float(row.std_rating)
        )
        users.append(user)

    
    items = []
    for row in item_stats_df.itertuples(index = False):
        item = models.ItemStat(
            movie_id = int(row.movie_id),
            rating_count = int(row.rating_count),
            mean_rating = float(row.mean_rating),
            std_rating = float(row.std_rating)
        )
        items.append(item)

    replace_all([models.UserStat, models.ItemStat], users + items)
        
        

# structs

# for similarity later
# column = rating - user_mean
def build_center_ratings(df: pd.DataFrame, user_stats_df: pd.DataFrame) -> pd.DataFrame:
    means = user_stats_df.set_index("user_id")["mean_rating"]
    df = df.copy()
    df["centered_rating"] = df["rating"] - df["user_id"].map(means)
    
    return df


# builds user_to_items[user_id] -> {movie_id: rating, ...}
# builds item_to_users[movie_id] -> {user_id: rating, ...}
def build_lookup_dicts(df: pd.DataFrame) -> tuple[dict[int, dict[int, float]], dict[int, dict[int, float]]]:
    user_to_items: dict[int, dict[int, float]] = {}
    for row in df.itertuples(index = False):
        user_to_items.setdefault(row.user_id, {})[row.movie_id] = row.rating
        
    item_to_users: dict[int, dict[int, float]] = {}
    for row in df.itertuples(index = False):
        item_to_users.setdefault(row.movie_id, {})[row.user_id] = row.rating
        
    return user_to_items, item_to_users





# OVERALL FUNCTION TO DO ALL THE SHIT ABOVE
def preprocess(min_user_ratings: int = MIN_USER_RATINGS, min_item_ratings: int = MIN_ITEM_RATINGS):
    df = load_ratings()
    df = deduplicate(df)
    df = filter_rating_range(df)
    df = apply_support_filters(df, min_user_ratings, min_item_ratings)
    
    user_stats_df, item_stats_df, global_mean = compute_stats(df)
    save_stats(user_stats_df, item_stats_df)
    
    df = build_center_ratings(df, user_stats_df)
    user_to_items, item_to_users = build_lookup_dicts(df)
    
    return df, user_to_items, item_to_users, global_mean



#cd backend/app/
# python -m utils.preprocessing

if __name__ == "__main__":
    ratings_df, user_to_items, item_to_users, global_mean = preprocess()
    
    print("Preprocessing done")
    print(f"users: {len(user_to_items):,}")
    print(f"items: {len(item_to_users):,}")
    print(f"ratings: {len(ratings_df):,}")
    print(f"global mean: {global_mean:.4f}")