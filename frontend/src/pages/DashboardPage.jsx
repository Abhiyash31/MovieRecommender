import { useAuth } from '../context/AuthContext.jsx'
import Navbar from '../components/Navbar.jsx'
import RatedMoviesList from '../components/RatedMoviesList.jsx'
import RecommendationsList from '../components/RecommendationsList.jsx'
import SimilarUsersList from '../components/SimilarUsersList.jsx'

function DashboardPage() {
    const { user } = useAuth()

    return (
        <div className = "dashboard-page">
            <Navbar />
            <div className = "dashboard-content">
                <RatedMoviesList userId = {user.user_id} />
                <RecommendationsList userId = {user.user_id} />
                <SimilarUsersList userId = {user.user_id} />
            </div>
        </div>
    )
}

export default DashboardPage
