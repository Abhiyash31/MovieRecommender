import sys
import data.models as models
from db import get_db
from config import settings

RATING_MIN = settings.rating_min
RATING_MAX = settings.rating_max

TOP_N_DEFAULT = 10

############################################################
# db loader helpers

# returns {movie_id: raw_rating}
def load_user_ratings(user_id: int) -> dict[int, float]:
    db = get_db()
    rows = db.query(models.Rating).filter(models.Rating.user_id == user_id).all()
    
    result = {}
    for r in rows:
        movie_id = r.movie_id
        rating = r.rating
        result[movie_id] = rating
        
    db.close()
    return result



#returns mean_rating for user_id from stats
def load_user_mean(user_id: int) -> float | None:
    db = get_db()
    row = db.query(models.UserStat).filter(models.UserStat.user_id == user_id).first()
    
    if row is not None:
        result = float(row.mean_rating)
    else:
        result = None
        
    db.close()
    return result


#returns [(neighbor_user_id, similarity)] ordered by rank for user_id
def load_user_neighbors(user_id: int) -> list[tuple[int, float]]:
    db = get_db()
    rows = (
        db.query(models.UserNeighbor)
        .filter(models.UserNeighbor.user_id == user_id)
        .order_by(models.UserNeighbor.rank)
        .all()
    )
    
    result = []
    for r in rows:
        result.append((r.neighbor_user_id, r.similarity))
        
    db.close()
    return result


#returns {user_id: {movie_id: rating}} for all given user_ids
def load_multi_user_ratings(user_ids: list[int]) -> dict[int, dict[int, float]]:
    if not user_ids:
        return {}
    
    db = get_db()
    rows = db.query(models.Rating).filter(models.Rating.user_id.in_(user_ids)).all()
    result: dict[int, dict[int, float]] = {}
    
    for r in rows:
        result.setdefault(r.user_id, {})[r.movie_id] = r.rating
        
    db.close()
    return result


def load_multi_user_means(user_ids: list[int]) -> dict[int, float]:
    if not user_ids:
        return {}
    
    db = get_db()
    rows = db.query(models.UserStat).filter(models.UserStat.user_id.in_(user_ids)).all()
    
    result = {}
    for r in rows:
        user_id = r.user_id
        mean_rating = float(r.mean_rating)
        result[user_id] = mean_rating
    
    db.close()
    return result



#returns {user_id: mean_rating}
def load_multi_item_neighbors(movie_ids: list[int]) -> dict[int, list[tuple[int, float]]]:
    if not movie_ids:
        return {}
    
    db = get_db()
    rows = (
        db.query(models.ItemNeighbor)
        .filter(models.ItemNeighbor.movie_id.in_(movie_ids))
        .order_by(models.ItemNeighbor.movie_id, models.ItemNeighbor.rank)
        .all()
    )
    result: dict[int, list[tuple[int, float]]] = {}
    for r in rows:
        result.setdefault(r.movie_id, []).append((r.neighbor_movie_id, r.similarity))
        
    db.close()
    return result


#returns up to limit (movie_id, mean_rating) ordered by rating_count desc
# excluding any movie_id in exclude_ids
def load_popularity_fallback(exclude_ids: set[int], limit: int) -> list[tuple[int, float]]:
    db = get_db()
    rows = (
        db.query(models.ItemStat)
        .order_by(models.ItemStat.rating_count.desc())
        .all()
    )
    result: list[tuple[int, float]] = []
    
    for r in rows:
        if r.movie_id not in exclude_ids:
            result.append((r.movie_id, float(r.mean_rating)))
            
        if len(result) >= limit:
            break
        
    db.close()
    return result

############################################################
# candidate info stuff

#gets unseen candidate movies from neighbor ratings
#returns {candidate_movie_id: [(sim, centered_r_vi), ...]}
def gather_user_cf_candidates(seen_ids: set[int], neighbors: list[tuple[int, float]], neighbor_ratings: dict[int, dict[int, float]], neighbor_means: dict[int, float]) -> dict[int, list[tuple[float, float]]]:
    candidates: dict[int, list[tuple[float, float]]] = {}
    for neighbor_id, sim in neighbors:
        mu_v = neighbor_means.get(neighbor_id, 0.0)
        
        for movie_id, rating in neighbor_ratings.get(neighbor_id, {}).items():
            if movie_id not in seen_ids:
                candidates.setdefault(movie_id, []).append((sim, rating - mu_v))
                
    return candidates



#gets unseen candidate movies from item neighbors of already rated items
#returns same as above but for items
def gather_item_cf_candidates(seen_ids: set[int], user_ratings: dict[int, float], user_mean: float, item_neighbors: dict[int, list[tuple[int, float]]]) -> dict[int, list[tuple[float, float]]]:
    candidates: dict[int, list[tuple[float, float]]] = {}
    for rated_movie_id, rating in user_ratings.items():
        centered_r_uj = rating - user_mean
        
        for neighbor_id, sim in item_neighbors.get(rated_movie_id, []):
            if neighbor_id not in seen_ids:
                candidates.setdefault(neighbor_id, []).append((sim, centered_r_uj))
                
    return candidates



############################################################
# scoring


# score formula: user_mean + sum(sim * centered_r) / sum(|sim|)
#if sum(|sim|) == 0, drop them
def score_candidates(user_mean: float, candidates: dict[int, list[float, float]]) -> dict[int, float]:
    scores: dict[int, float] = {}
    for movie_id, contributions in candidates.items():
        abs_sim_sum = 0
        for s, _ in contributions:
            abs_sim_sum += abs(s)
            
        if abs_sim_sum == 0:
            continue
        
        weighted_sum = 0
        for s, cr in contributions:
            weighted_sum += s * cr
            
        scores[movie_id] = user_mean + weighted_sum / abs_sim_sum
        
    return scores


# clips scores to [RATING_MIN, RATING_MAX]
def clamp_scores(scores: dict[int, float]) -> dict[int, float]:
    data = {}
    
    for mid, score in scores.items():
        data[mid] = max(RATING_MIN, min(RATING_MAX, score))
        
    return data


# select top-limit (movie_id, score) pairs, sort by score desc, ties by movie_id asc
def rank_scores(scores: dict[int, float], limit: int) -> list[tuple[int, float]]:
    return sorted(scores.items(), key = lambda x: (-x[1], x[0]))[:limit]




#converts (movie_id, score) to dict
def build_result(ranked: list[tuple[int, float]], reason: str) -> list[dict]:
    data = []
    for mid, score in ranked:
        data.append({
            "movie_id" : mid,
            "score" : score,
            "reason" : reason
        })
        
    return data



############################################################
# main functions


def recommend_user_cf(user_id: int, limit: int = TOP_N_DEFAULT) -> list[dict]:
    user_mean = load_user_mean(user_id)
    if user_mean is None:
        fallback = load_popularity_fallback(set(), limit)
        return build_result(fallback, "popularity_fallback")
    
    user_ratings = load_user_ratings(user_id)
    seen_ids = set(user_ratings.keys())
    
    neighbors = load_user_neighbors(user_id)
    if not neighbors:
        fallback = load_popularity_fallback(seen_ids, limit)
        return build_result(fallback, "popularity_fallback")
    
    neighbors_ids = []
    for nid, _ in neighbors:
        neighbors_ids.append(nid)
        
    neighbor_ratings = load_multi_user_ratings(neighbors_ids)
    neighbor_means = load_multi_user_means(neighbors_ids)
    
    candidates = gather_user_cf_candidates(seen_ids, neighbors, neighbor_ratings, neighbor_means)
    scores = clamp_scores(score_candidates(user_mean, candidates))
    
    results: list[dict] = []
    if scores:
        results = build_result(rank_scores(scores, limit), "user_cf")
        
    if len(results) < limit:
        already_covered = set()
        
        for mid in seen_ids:
            already_covered.add(mid)
            
        for r in results:
            movie_id = r["movie_id"]
            already_covered.add(movie_id)
            
        fallback = load_popularity_fallback(already_covered, limit - len(results))
        results += build_result(fallback, "popularity_fallback")
        
    return results



# same as above but for item stuff
def recommend_item_cf(user_id: int, limit: int = TOP_N_DEFAULT) -> list[dict]:
    user_mean = load_user_mean(user_id)
    if user_mean is None:
        fallback = load_popularity_fallback(set(), limit)
        return build_result(fallback, "popularity_fallback")
    
    user_ratings = load_user_ratings(user_id)
    seen_ids = set(user_ratings.keys())
    
    if not user_ratings:
        fallback = load_popularity_fallback(seen_ids, limit)
        return build_result(fallback, "popularity_fallback")
    
    item_neighbors = load_multi_item_neighbors(list(user_ratings.keys()))
    candidates = gather_item_cf_candidates(seen_ids, user_ratings, user_mean, item_neighbors)
    scores = clamp_scores(score_candidates(user_mean, candidates))
    
    results: list[dict] = []
    if scores:
        results = build_result(rank_scores(scores, limit), "item_cf")
        
    if len(results) < limit:
        already_covered = set()
        
        for mid in seen_ids:
            already_covered.add(mid)
            
        for r in results:
            movie_id = r["movie_id"]
            already_covered.add(movie_id)
            
        fallback = load_popularity_fallback(already_covered, limit - len(results))
        results += build_result(fallback, "popularity_fallback")
        
    return results




if __name__ == "__main__":
    user_id = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    
    print(f"User-CF recommendations for user {user_id}:")
    for r in recommend_user_cf(user_id, limit):
        print(f"movie={r['movie_id']:>6}  score={r['score']:.3f}  ({r['reason']})")

    print()
    print(f"Item-CF recommendations for user {user_id}:")
    for r in recommend_item_cf(user_id, limit):
        print(f"movie={r['movie_id']:>6}  score={r['score']:.3f}  ({r['reason']})")