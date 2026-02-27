function UserCard({ neighbor_user_id, similarity, overlap_count, rank }) {
    const pct = (similarity * 100).toFixed(1)

    return (
        <div className = "user-card">
            <div className = "user-card-rank">#{rank}</div>
            <div className = "user-card-body">
                <div className = "user-card-id">User {neighbor_user_id}</div>
                <div className = "user-card-overlap">{overlap_count} movies in common</div>
            </div>
            <div className="user-card-similarity">{pct}%</div>
        </div>
    )
}

export default UserCard
