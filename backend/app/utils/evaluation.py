import math
import pandas as pd

from config import settings
import utils.preprocessing as pre
import utils.similarity as sim
import utils.recommendations as rec


#pre.load_ratings, ...
#sim.generate_user_pair_stat...

RATING_MIN = settings.rating_min
RATING_MAX = settings.rating_max
MIN_OVERLAP_USERS = settings.min_overlap_users
ALPHA_USER = settings.alpha_user
K_USER = settings.k_user
MIN_SIMILARITY = settings.min_similarity
MIN_OVERLAP_ITEMS = settings.min_overlap_items
ALPHA_ITEM = settings.alpha_item
K_ITEM = settings.k_item

TEST_FRACTION = 0.2
RANDOM_STATE = 42
MIN_TRAIN_RATINGS = 3



# split the ratings dataframe into a training and test set
# training to build neighbors
# test for prediction accuracy
def split_train_test(ratings_df: pd.DataFrame, test_fraction: float = TEST_FRACTION, random_state: int = RANDOM_STATE, min_train_ratings: int = MIN_TRAIN_RATINGS) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_rows = []
    test_rows = []
    
    for user_id, group in ratings_df.groupby("user_id"):
        n = len(group)
        n_test = math.ceil(n * test_fraction)
        n_train = n - n_test
        
        if n_train < min_train_ratings:
            train_rows.append(group)
            continue
        
        sampled_test = group.sample(n = n_test, random_state = random_state)
        sampled_train = group.drop(index = sampled_test.index)
        
        train_rows.append(sampled_train)
        test_rows.append(sampled_test)
        
    if train_rows:
        train_df = pd.concat(train_rows).reset_index(drop = True)
    else:
        train_df = pd.DataFrame(columns = ratings_df.columns)
        
    if test_rows:
        test_df = pd.concat(test_rows).reset_index(drop = True)
    else:
        test_df = pd.DataFrame(columns = ratings_df.columns)    
    
    
    return train_df, test_df



# build user-user and item-item neighbor tables form training ratings only
# dont touch db
# returns [user_id, neighbor_user_id, similarity, overlap_count, rank]
def build_user_neighbors_in_memory(train_df: pd.DataFrame, min_overlap_users: int = MIN_OVERLAP_USERS, alpha_user: float = ALPHA_USER, k_user: int = K_USER, min_similarity: float = MIN_SIMILARITY) -> pd.DataFrame:
    user_pairs = sim.generate_user_pair_stats(train_df)
    sim_df = sim.compute_similarity(user_pairs, min_overlap_users, alpha_user, min_similarity)
    user_neighbor_df = sim.build_top_k_neighbors(sim_df, k_user)
    
    return user_neighbor_df

## returns [movie_id, neighbor_movie_id, similarity, overlap_count, rank]
def build_item_neighbors_in_memory(train_df: pd.DataFrame, min_overlap_items: int = MIN_OVERLAP_ITEMS, alpha_item: float = ALPHA_ITEM, k_item: int = K_ITEM, min_similarity: float = MIN_SIMILARITY) -> pd.DataFrame:
    item_pairs = sim.generate_item_pair_stats(train_df)
    sim_df = sim.compute_item_similarity(item_pairs, min_overlap_items, alpha_item, min_similarity)
    item_neighbor_df = sim.build_top_k_item_neighbors(sim_df, k_item)
    
    return item_neighbor_df


# given a (user_id, movie_id) test pair, compute predicted rating
def predict_user_cf(movie_id: int, user_mean: float, user_ratings: dict[int, float], neighbors: list[tuple[int, float]], neighbor_ratings: dict[int, dict[int, float]], neighbor_means: dict[int, float]) -> float | None:
    seen_ids = set(user_ratings.keys())
    candidates = rec.gather_user_cf_candidates(seen_ids, neighbors, neighbor_ratings, neighbor_means)
    scores = rec.clamp_scores(rec.score_candidates(user_mean, candidates))
    
    return scores.get(movie_id)


def predict_item_cf(user_id: int, movie_id: int, user_mean: float, user_ratings: dict[int, float], item_neighbors: dict[int, list[tuple[int, float]]]) -> float | None:
    seen_ids = set(user_ratings.keys())
    candidates = rec.gather_item_cf_candidates(seen_ids, user_ratings, user_mean, item_neighbors)
    scores = rec.clamp_scores(rec.score_candidates(user_mean, candidates))
    
    return scores.get(movie_id)



# metric calculations

#returns mean(|predicted - actual|) or like nothing
def compute_mae(predictions: list[tuple[float, float]]) -> float:
    if not predictions:
        return float('nan')
    
    preds = []
    for predicted, actual in predictions:
        preds.append(abs(predicted - actual))
        
    return sum(preds) / len(preds)



# return sqrt(mean((predicted - actual)^2))
def compute_rmse(predictions: list[tuple[float, float]]) -> float:
    if not predictions:
        return float('nan')
    
    preds = []
    for predicted, actual in predictions:
        preds.append(math.pow((predicted - actual), 2))
        
    avg = sum(preds) / len(preds)
    return math.sqrt(avg)
    

# returns n_predicted / n_total as a fraction between [0, 1]
def compute_coverage(n_predicted: int, n_total: int) -> float:
    if n_total == 0:
        return 0.0
    
    cov = n_predicted / n_total
    return max(0.0, min(1.0, cov))





# Full build funcs
# split -> neighbor build -> predict -> metric
def evaluate_user_cf(train_df: pd.DataFrame, test_df: pd.DataFrame, user_neighbors_df: pd.DataFrame) -> dict:
    user_means = train_df.groupby("user_id")["rating"].mean().to_dict()
    
    user_ratings = (
        train_df.groupby("user_id")
        .apply(lambda g: dict(zip(g["movie_id"], g["rating"])))
        .to_dict()
    )
    
    user_neighbors_lookup = (
        user_neighbors_df.groupby("user_id")
        .apply(lambda g: list(zip(g["neighbor_user_id"], g["similarity"])))
        .to_dict()
    )

    neighbor_user_ids = set(user_neighbors_df["neighbor_user_id"].unique())
    neighbor_df = train_df[train_df["user_id"].isin(neighbor_user_ids)]

    neighbor_ratings = (
        neighbor_df.groupby("user_id")
        .apply(lambda g: dict(zip(g["movie_id"], g["rating"])))
        .to_dict()
    )

    neighbor_means = neighbor_df.groupby("user_id")["rating"].mean().to_dict()

    predictions = []

    for _, row in test_df.iterrows():
        user_id = row["user_id"]
        movie_id = row["movie_id"]
        actual = row["rating"]

        if user_id not in user_neighbors_lookup:
            continue

        user_mean = user_means.get(user_id, 0.0)
        neighbors = user_neighbors_lookup[user_id]

        predicted = predict_user_cf(movie_id, user_mean, user_ratings.get(user_id, {}), neighbors, neighbor_ratings, neighbor_means)

        if predicted is not None:
            predictions.append((predicted, actual))

    n_test_pairs = len(test_df)
    n_predicted = len(predictions)
    
    cf_data = {
        "algorithm" : "user_cf",
        "n_test_pairs" : n_test_pairs,
        "n_predicted" : n_predicted,
        "coverage" : compute_coverage(n_predicted, n_test_pairs),
        "mae" : compute_mae(predictions),
        "rmse" : compute_rmse(predictions)
    }

    return cf_data



def evaluate_item_cf(train_df: pd.DataFrame, test_df: pd.DataFrame, item_neighbors_df: pd.DataFrame) -> dict:
    user_means = train_df.groupby("user_id")["rating"].mean().to_dict()

    user_ratings = (
        train_df.groupby("user_id")
        .apply(lambda g: dict(zip(g["movie_id"], g["rating"])))
        .to_dict()
    )

    item_neighbors_lookup = (
        item_neighbors_df.groupby("movie_id")
        .apply(lambda g: list(zip(g["neighbor_movie_id"], g["similarity"])))
        .to_dict()
    )

    predictions = []

    for _, row in test_df.iterrows():
        user_id = row["user_id"]
        movie_id = row["movie_id"]
        actual = row["rating"]

        if user_id not in user_ratings:
            continue

        user_mean = user_means.get(user_id, 0.0)
        ratings = user_ratings[user_id]

        predicted = predict_item_cf(user_id, movie_id, user_mean, ratings, item_neighbors_lookup)

        if predicted is not None:
            predictions.append((predicted, actual))

    n_test_pairs = len(test_df)
    n_predicted = len(predictions)
    
    cf_data = {
        "algorithm": "item_cf",
        "n_test_pairs": n_test_pairs,
        "n_predicted": n_predicted,
        "coverage": compute_coverage(n_predicted, n_test_pairs),
        "mae": compute_mae(predictions),
        "rmse": compute_rmse(predictions),
    }

    return cf_data




def run_evaluation(test_fraction: float = TEST_FRACTION, random_state: int = RANDOM_STATE) -> dict:
    ratings = pre.load_ratings()
    
    ratings = pre.deduplicate(ratings)
    ratings = pre.filter_rating_range(ratings)
    ratings = pre.apply_support_filters(ratings)
    
    train_df, test_df = split_train_test(ratings, test_fraction, random_state)

    user_stats_df, _, _ = pre.compute_stats(train_df)
    train_centered_df = pre.build_center_ratings(train_df, user_stats_df)

    user_neighbors = build_user_neighbors_in_memory(train_centered_df)
    item_neighbors = build_item_neighbors_in_memory(train_centered_df)
    
    evaluation_data = {
        "user_cf" : evaluate_user_cf(train_df, test_df, user_neighbors),
        "item_cf" : evaluate_item_cf(train_df, test_df, item_neighbors)
    }
    
    return evaluation_data


# python -m utils.evaluation 
# prints the comparison table

if __name__ == "__main__":
    print("=== Evaluation Started ===")
    results = run_evaluation()
    print("=== Evaluation Done ===\n")

    header = f"{'Algorithm':<12} | {'Test Pairs':>10} | {'Predicted':>9} | {'Coverage':>9} | {'MAE':>6} | {'RMSE':>6}"
    separator = "-" * len(header)
    print(header)
    print(separator)
    for key in ("user_cf", "item_cf"):
        r = results[key]
        print(
            f"{r['algorithm']:<12} | {r['n_test_pairs']:>10,} | {r['n_predicted']:>9,} | "
            f"{r['coverage']:>8.1%} | {r['mae']:>6.3f} | {r['rmse']:>6.3f}"
        )
