import { useState, useEffect } from 'react'
import api from '../utils/api'
import UserCard from './UserCard'

function SimilarUsersList({ userId }) {
    const [neighbors, setNeighbors] = useState([])
    const [loading, setLoading] = useState(true)
    const [error, setError] = useState('')

    useEffect(() => {
        api.get(`/api/users/${userId}/neighbors?limit=10`)
            .then((res) => setNeighbors(res.data.neighbors))
            .catch(() => setError('Failed to load similar users.'))
            .finally(() => setLoading(false))
    }, [userId])

    return (
        <div className = "panel">
            <div className = "panel-header">
                <div className = "panel-title">Similar Users</div>
                {!loading && neighbors.length > 0 && (
                    <div className = "panel-subtitle">Top {neighbors.length} most similar</div>
                )}
            </div>

            <div className = "panel-body">
                {loading && <div className = "panel-loading">Loading...</div>}
                {error && <div className = "panel-empty">{error}</div>}
                {!loading && neighbors.length === 0 && (
                    <div className = "panel-empty">No similar users found.</div>
                )}
                {neighbors.map((n) => (
                    <UserCard
                        key = {n.neighbor_user_id}
                        neighbor_user_id = {n.neighbor_user_id}
                        similarity = {n.similarity}
                        overlap_count = {n.overlap_count}
                        rank = {n.rank}
                    />
                ))}
            </div>
        </div>
    )
}

export default SimilarUsersList
