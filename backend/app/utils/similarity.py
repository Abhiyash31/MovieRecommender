import numpy as np
import pandas as pd

import data.models as models
from db import replace_all
from utils.preprocessing import preprocess

MIN_OVERLAP_USERS = 3
ALPHA_USER = 10.0
K_USER = 40
MIN_SIMILARITY = 0.0

# finds every pair of users rated smae movie
# summarizes ratings to numbers for cosine similarity
def generate_user_pair_stats(ratings_df: pd.DataFrame) -> pd.DataFrame:
    merged = ratings_df.merge(ratings_df, on = "movie_id", suffixes = ("_x", "_y"))
    merged = merged[merged["user_id_x"] < merged["user_id_y"]]
    
    merged = merged.copy()
    merged["prod"] = merged["centered_rating_x"] * merged["centered_rating_y"]
    merged["sq_x"] = merged["centered_rating_x"] ** 2
    merged["sq_y"] = merged["centered_rating_y"] ** 2
    
    agg_func_args = {
        "overlap_count" : ("prod", "size"),
        "numerator" : ("prod", "sum"),
        "denom_x" : ("sq_x", "sum"),
        "denom_y" : ("sq_y", "sum"),
    }
    
    pair_stats = (merged.groupby(["user_id_x", "user_id_y"]).agg(**agg_func_args).reset_index())
    return pair_stats
    
    
    
    
# filter 
# get raw cosine sim = numerator / sqrt(denom_x * denom_y)
# sim *= overlap / (overlap + alpha)
# clip to [-1, 1]

def compute_similarity(pair_stats_df: pd.DataFrame, min_overlap_users: int = MIN_OVERLAP_USERS, alpha_user: float = ALPHA_USER, min_similarity: float = MIN_SIMILARITY,) -> pd.DataFrame:
    df = pair_stats_df[pair_stats_df["overlap_count"] >= min_overlap_users].copy()
    
    df["denom"] = np.sqrt(df["denom_x"] * df["denom_y"])
    df["sim"] = np.where(df["denom"] > 0, df["numerator"] / df["denom"], np.nan)
    
    df = df[np.isfinite(df["similarity"])]
    df["similarity"] = df["similarity"].clip(-1.0, 1.0)
    df = df[df["similarity"] > min_similarity]
    
    return df[["user_id_x", "user_id_y", "similarity", "overlap_count"]].reset_index(drop=True)
