// mode = 'rated' = shows star rating + date
// mode = 'recommended' = shows predicted score + reason

function formatDate(rated_at) {
    if (!rated_at) return null

    const d = typeof rated_at === 'number' ? new Date(rated_at * 1000) : new Date(rated_at)
    if (isNaN(d)) return null
    return d.toLocaleDateString('en-US', { year: 'numeric', month: 'short', day: 'numeric' })
}

function Star({ type }) {
    const path = "M12 .587l3.668 7.431L24 9.75l-6 5.845L19.335 24 12 19.897 4.665 24 6 15.595 0 9.75l8.332-1.732z"

    if (type === "full") {
        return (
            <svg width = "18" height = "18" viewBox = "0 0 24 24" fill = "gold">
                <path d = {path} />
            </svg>
        )
    }

    if (type === "half") {
        return (
            <svg width = "18" height = "18" viewBox = "0 0 24 24">
                <defs>
                    <linearGradient id = "halfGrad">
                        <stop offset = "50%" stopColor = "gold" />
                        <stop offset = "50%" stopColor = "lightgray" />
                    </linearGradient>
                </defs>
                <path d = {path} fill = "url(#halfGrad)" />
            </svg>
        )
    }

    return (
        <svg width="18" height="18" viewBox="0 0 24 24" fill="lightgray">
            <path d={path} />
        </svg>
    )
}

function starsFor(rating) {
    const full = Math.floor(rating)
    const half = rating % 1 >= 0.5 ? 1 : 0
    const empty = 5 - full - half

    const stars = [
        ...Array(full).fill("full"),
        ...(half ? ["half"] : []),
        ...Array(empty).fill("empty"),
    ]

    return (
        <div style={{ display: "flex", gap: "2px" }}>
            {stars.map((type, i) => (
                <Star key = {i} type = {type} />
            ))}
        </div>
    )
}

function reasonLabel(reason) {
    if (!reason) return null
    if (reason === 'user_cf') return 'User CF'
    if (reason === 'item_cf') return 'Item CF'
    if (reason === 'popularity_fallback') return 'Popular'
    return reason
}

function MovieCard({ title, release_year, genres = [], rating, rated_at, predicted_score, reason, mode = 'rated' }) {
    return (
        <div className = "movie-card">
            <div className = "movie-card-title">
                {title}
                {release_year && <span className = "movie-card-year">({release_year})</span>}
            </div>

            {genres.length > 0 && (
                <div className = "movie-card-genres">
                    {genres.map((g) => (
                        <span key = {g} className = "movie-card-genre">{g}</span>
                    ))}
                </div>
            )}

            <div className = "movie-card-footer">
                {mode === 'rated' && rating != null && (
                    <>
                        <div>
                            <span className = "movie-card-stars">{starsFor(rating)}</span>
                            <span className = "movie-card-rating-val">{rating}/5</span>
                        </div>
                        {rated_at && (
                            <span className = "movie-card-date">{formatDate(rated_at)}</span>
                        )}
                    </>
                )}

                {mode === 'recommended' && predicted_score != null && (
                    <>
                        <span className = "movie-card-score">Score: {predicted_score.toFixed(2)}</span>
                        {reason && (
                            <span className = "movie-card-reason">{reasonLabel(reason)}</span>
                        )}
                    </>
                )}
            </div>
        </div>
    )
}

export default MovieCard
