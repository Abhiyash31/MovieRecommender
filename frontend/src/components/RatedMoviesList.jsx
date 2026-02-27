import { useState, useEffect } from 'react'
import api from '../utils/api'
import MovieCard from './MovieCard'

const PAGE_SIZE = 20

function RatedMoviesList({ userId }) {
    const [ratings, setRatings] = useState([])
    const [total, setTotal] = useState(0)
    const [offset, setOffset] = useState(0)
    const [loading, setLoading] = useState(true)
    const [loadingMore, setLoadingMore] = useState(false)
    const [error, setError] = useState('')

    useEffect(() => {
        setLoading(true)
        api.get(`/api/users/${userId}/ratings?limit=${PAGE_SIZE}&offset=0`)
            .then((res) => {
                setRatings(res.data.ratings)
                setTotal(res.data.total)
                setOffset(PAGE_SIZE)
            })
            .catch(() => setError('Failed to load ratings.'))
            .finally(() => setLoading(false))
    }, [userId])

    const loadMore = () => {
        setLoadingMore(true)
        api.get(`/api/users/${userId}/ratings?limit=${PAGE_SIZE}&offset=${offset}`)
            .then((res) => {
                setRatings((prev) => [...prev, ...res.data.ratings])
                setOffset((prev) => prev + PAGE_SIZE)
            })
            .catch(() => setError('Failed to load more ratings.'))
            .finally(() => setLoadingMore(false))
    }

    const hasMore = ratings.length < total

    return (
        <div className = "panel">
            <div className = "panel-header">
                <div className = "panel-title">Movies You've Rated</div>
                {!loading && (
                    <div className = "panel-subtitle">{total} ratings total</div>
                )}
            </div>

            <div className = "panel-body">
                {loading && <div className = "panel-loading">Loading...</div>}
                {error && <div className = "panel-empty">{error}</div>}
                {!loading && ratings.length === 0 && (
                    <div className = "panel-empty">No ratings found.</div>
                )}
                {ratings.map((r) => (
                    <MovieCard
                        key = {r.movie_id}
                        title = {r.title}
                        release_year = {r.release_year}
                        genres = {r.genres}
                        rating = {r.rating}
                        rated_at = {r.rated_at}
                        mode = "rated"
                    />
                ))}
            </div>

            {hasMore && (
                <div className = "panel-footer">
                    <button
                        className = "load-more-btn"
                        onClick = {loadMore}
                        disabled = {loadingMore}
                    >
                        {loadingMore ? 'Loading...' : `Load more (${total - ratings.length} remaining)`}
                    </button>
                </div>
            )}
        </div>
    )
}

export default RatedMoviesList
