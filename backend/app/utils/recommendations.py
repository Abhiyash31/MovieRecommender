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