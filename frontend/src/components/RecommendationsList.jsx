import { useState, useEffect } from 'react'
import api from '../utils/api'
import MovieCard from './MovieCard'

function RecommendationsList({ userId }) {
    const [algorithm, setAlgorithm] = useState('user')
    const [cards, setCards] = useState([])
    const [loading, setLoading] = useState(true)
    const [error, setError] = useState('')

    useEffect(() => {
        setLoading(true)
        setError('')
        setCards([])

        api.get(`/api/recommendations/${userId}?algorithm=${algorithm}&limit=20`)
            .then(async (res) => {
                const recs = res.data.recommendations  // [{movie_id, score, reason}]
                if (recs.length === 0) {
                    setCards([])
                    return
                }

                // bulk-fetch movie metadata
                const ids = recs.map((r) => r.movie_id).join(',')
                const moviesRes = await api.get(`/api/movies?ids=${ids}`)
                const movieMap = {}
                for (const m of moviesRes.data) {
                    movieMap[m.movie_id] = m
                }

                // merge recommendation scores with movie metadata
                const merged = recs.map((r) => ({
                    ...movieMap[r.movie_id],
                    predicted_score: r.score,
                    reason: r.reason,
                }))
                setCards(merged)
            })
            .catch(() => setError('Failed to load recommendations.'))
            .finally(() => setLoading(false))
    }, [userId, algorithm])

    return (
        <div className = "panel">
            <div className = "panel-header">
                <div className = "panel-title">Recommended for You</div>
                <div className = "algo-toggle">
                    {['user', 'item'].map((alg) => (
                        <button
                            key = {alg}
                            className = {`algo-toggle-btn${algorithm === alg ? ' active' : ''}`}
                            onClick = {() => setAlgorithm(alg)}
                        >
                            {alg === 'user' ? 'User-Based' : 'Item-Based'}
                        </button>
                    ))}
                </div>
            </div>

            <div className = "panel-body">
                {loading && <div className = "panel-loading">Loading...</div>}
                {error && <div className = "panel-empty">{error}</div>}
                {!loading && cards.length === 0 && (
                    <div className = "panel-empty">No recommendations found.</div>
                )}
                {cards.map((c, i) => (
                    <MovieCard
                        key = {`${c.movie_id}-${i}`}
                        title = {c.title}
                        release_year = {c.release_year}
                        genres = {c.genres || []}
                        predicted_score = {c.predicted_score}
                        reason = {c.reason}
                        mode = "recommended"
                    />
                ))}
            </div>
        </div>
    )
}

export default RecommendationsList
