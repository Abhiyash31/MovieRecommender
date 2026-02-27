import Navbar from '../components/Navbar.jsx'
import RatedMoviesList from '../components/RatedMoviesList.jsx'
import RecommendationsList from '../components/RecommendationsList.jsx'
import { useAuth } from '../context/AuthContext.jsx'

function DashboardPage() {
    const {user} = useAuth()

    return (
        <>
            <Navbar />
            <div style = {{padding: '2rem'}}>
                <RatedMoviesList userId = {user.user_id} />
            </div>
        </>
        
    )
}

export default DashboardPage
