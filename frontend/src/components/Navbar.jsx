import { useAuth } from '../context/AuthContext.jsx'

function Navbar() {
    const { user, logout } = useAuth()

    return (
        <nav className = "navbar">
            <div className = "navbar-brand">CineMatch</div>

            <div className = "navbar-right">
                <p className = "navbar-username">
                    Signed in as <span>{user?.username}</span>
                </p>
                <button className = "navbar-logout" onClick={logout}>
                    Sign Out
                </button>
            </div>
            
        </nav>
    )
}

export default Navbar
