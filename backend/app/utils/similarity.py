import numpy as np
import pandas as pd

import data.models as models
from db import replace_all
from utils.preprocessing import preprocess
from config import settings

MIN_OVERLAP_USERS = settings.min_overlap_users
ALPHA_USER = settings.alpha_user
K_USER = settings.k_user
MIN_SIMILARITY = settings.min_similarity

MIN_OVERLAP_ITEMS = settings.min_overlap_items
ALPHA_ITEM = settings.alpha_item
K_ITEM = settings.k_item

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

    df["shrink"] = df["overlap_count"] / (df["overlap_count"] + alpha_user)
    df["similarity"] = df["sim"] * df["shrink"]


    df = df[np.isfinite(df["similarity"])]
    df["similarity"] = df["similarity"].clip(-1.0, 1.0)
    df = df[df["similarity"] > min_similarity]

    return df[["user_id_x", "user_id_y", "similarity", "overlap_count"]].reset_index(drop = True)




# similarity pairs of neighbors
def build_top_k_neighbors(sim_df: pd.DataFrame, k_user: int = K_USER) -> pd.DataFrame:
    fwd = sim_df[["user_id_x", "user_id_y", "similarity", "overlap_count"]].copy()
    fwd = fwd.rename(columns = {"user_id_x": "user_id", "user_id_y": "neighbor_user_id"})

    rev = sim_df[["user_id_y", "user_id_x", "similarity", "overlap_count"]].copy()
    rev = rev.rename(columns = {"user_id_y": "user_id", "user_id_x": "neighbor_user_id"})
    
    directed = pd.concat([fwd, rev], ignore_index = True)
    
    directed = directed.sort_values(
        ["user_id", "similarity", "overlap_count", "neighbor_user_id"],
        ascending = [True, False, False, True]
    ).reset_index(drop = True)
    
    directed["rank"] = directed.groupby("user_id").cumcount() + 1
    directed = directed[directed["rank"] <= k_user].reset_index(drop = True)
    
    return directed[["user_id", "neighbor_user_id", "similarity", "overlap_count", "rank"]]



# save the neighbor data
def save_user_neighbors(neighbors_df: pd.DataFrame) -> None:
    neighbors = []
    for row in neighbors_df.itertuples(index = False):
        neighbor = models.UserNeighbor(
            user_id = int(row.user_id),
            neighbor_user_id = int(row.neighbor_user_id),
            similarity = float(row.similarity),
            overlap_count = int(row.overlap_count),
            rank = int(row.rank)
        )
        neighbors.append(neighbor)
        
    replace_all([models.UserNeighbor], neighbors)
    
    



# FULL FUNCTION FLOW
def recompute_user_neighbors(min_overlap_users: int = MIN_OVERLAP_USERS, alpha_user: float = ALPHA_USER, k_user: int = K_USER, min_similarity: float = MIN_SIMILARITY) -> pd.DataFrame:
    ratings_df, _, _, _ = preprocess()

    pair_stats = generate_user_pair_stats(ratings_df)
    sim_df = compute_similarity(pair_stats, min_overlap_users, alpha_user, min_similarity)
    neighbors_df = build_top_k_neighbors(sim_df, k_user)
    
    save_user_neighbors(neighbors_df)
    return neighbors_df



# finds every pair of items rated by the same user
# summarizes ratings to numbers for adjusted cosine similarity
def generate_item_pair_stats(ratings_df: pd.DataFrame) -> pd.DataFrame:
    merged = ratings_df.merge(ratings_df, on = "user_id", suffixes = ("_x", "_y"))
    merged = merged[merged["movie_id_x"] < merged["movie_id_y"]]

    merged = merged.copy()
    merged["prod"] = merged["centered_rating_x"] * merged["centered_rating_y"]
    merged["sq_x"] = merged["centered_rating_x"] ** 2
    merged["sq_y"] = merged["centered_rating_y"] ** 2

    agg_func_args = {
        "overlap_count": ("prod", "size"),
        "numerator": ("prod", "sum"),
        "denom_x": ("sq_x", "sum"),
        "denom_y": ("sq_y", "sum"),
    }

    pair_stats = (merged.groupby(["movie_id_x", "movie_id_y"]).agg(**agg_func_args).reset_index())
    return pair_stats


def compute_item_similarity(pair_stats_df: pd.DataFrame, min_overlap_items: int = MIN_OVERLAP_ITEMS, alpha_item: float = ALPHA_ITEM, min_similarity: float = MIN_SIMILARITY) -> pd.DataFrame:
    df = pair_stats_df[pair_stats_df["overlap_count"] >= min_overlap_items].copy()

    df["denom"] = np.sqrt(df["denom_x"] * df["denom_y"])
    df["sim"] = np.where(df["denom"] > 0, df["numerator"] / df["denom"], np.nan)

    df["shrink"] = df["overlap_count"] / (df["overlap_count"] + alpha_item)
    df["similarity"] = df["sim"] * df["shrink"]

    df = df[np.isfinite(df["similarity"])]
    df["similarity"] = df["similarity"].clip(-1.0, 1.0)
    df = df[df["similarity"] > min_similarity]

    return df[["movie_id_x", "movie_id_y", "similarity", "overlap_count"]].reset_index(drop = True)


def build_top_k_item_neighbors(sim_df: pd.DataFrame, k_item: int = K_ITEM) -> pd.DataFrame:
    fwd = sim_df[["movie_id_x", "movie_id_y", "similarity", "overlap_count"]].copy()
    fwd = fwd.rename(columns = {"movie_id_x": "movie_id", "movie_id_y": "neighbor_movie_id"})

    rev = sim_df[["movie_id_y", "movie_id_x", "similarity", "overlap_count"]].copy()
    rev = rev.rename(columns = {"movie_id_y": "movie_id", "movie_id_x": "neighbor_movie_id"})

    directed = pd.concat([fwd, rev], ignore_index = True)

    directed = directed.sort_values(["movie_id", "similarity", "overlap_count", "neighbor_movie_id"], ascending = [True, False, False, True]).reset_index(drop = True)

    directed["rank"] = directed.groupby("movie_id").cumcount() + 1
    directed = directed[directed["rank"] <= k_item].reset_index(drop = True)

    return directed[["movie_id", "neighbor_movie_id", "similarity", "overlap_count", "rank"]]


def save_item_neighbors(neighbors_df: pd.DataFrame) -> None:
    neighbors = []
    for row in neighbors_df.itertuples(index = False):
        neighbor = models.ItemNeighbor(
            movie_id = int(row.movie_id),
            neighbor_movie_id = int(row.neighbor_movie_id),
            similarity = float(row.similarity),
            overlap_count = int(row.overlap_count),
            rank = int(row.rank)
        )
        neighbors.append(neighbor)

    replace_all([models.ItemNeighbor], neighbors)


def recompute_item_neighbors(min_overlap_items: int = MIN_OVERLAP_ITEMS, alpha_item: float = ALPHA_ITEM, k_item: int = K_ITEM, min_similarity: float = MIN_SIMILARITY) -> pd.DataFrame:
    ratings_df, _, _, _ = preprocess()

    pair_stats = generate_item_pair_stats(ratings_df)
    sim_df = compute_item_similarity(pair_stats, min_overlap_items, alpha_item, min_similarity)
    neighbors_df = build_top_k_item_neighbors(sim_df, k_item)

    save_item_neighbors(neighbors_df)
    return neighbors_df


if __name__ == "__main__":
    user_neighbors_df = recompute_user_neighbors()
    
    print("User similarity recompute done")
    print(f"Total neighbor pairs: {len(user_neighbors_df):,}")
    print(f"Unique users with neighbors: {user_neighbors_df['user_id'].nunique():,}")
    
    if len(user_neighbors_df):
        print(f"Max rank assigned: {int(user_neighbors_df['rank'].max())}")
    else:
        print("Max rank assigned: 0")

    print()

    item_neighbors_df = recompute_item_neighbors()
    
    print("Item similarity recompute done")
    print(f"Total neighbor pairs: {len(item_neighbors_df):,}")
    print(f"Unique items with neighbors: {item_neighbors_df['movie_id'].nunique():,}")
    
    if len(item_neighbors_df):
        print(f"Max rank assigned: {int(item_neighbors_df['rank'].max())}")
    else:
        print("Max rank assigned: 0")