import { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { useAuth } from '../context/AuthContext.jsx'
import movie from '../assets/movie.svg'

function LoginPage() {
    const { login, register } = useAuth()
    const navigate = useNavigate()

    const [tab, setTab] = useState('login')
    const [username, setUsername] = useState('')
    const [password, setPassword] = useState('')
    const [userId, setUserId] = useState('')
    const [error, setError] = useState('')
    const [loading, setLoading] = useState(false)

    const handleTabSwitch = (newTab) => {
        setTab(newTab)
        setUsername('')
        setPassword('')
        setUserId('')
        setError('')
    }

    const handleSubmit = async (e) => {
        e.preventDefault()
        setError('')
        setLoading(true)

        try {
            if (tab === 'login') {
                await login(username, password)
            } else {
                await register(username, password, parseInt(userId))
            }
            navigate('/dashboard')

        } catch (err) {
            setError(err.response?.data?.detail || 'Something went wrong. Please try again.')
        } finally {
            setLoading(false)
        }
    }

    return (
        <div className = "login-bg">
            {/* top icons */}
            <div className = "mb-10 text-cecnter">
                <div className = "mb-2">
                    <img src = {movie} alt = "Movie" className = "w-10 h-10" />
                </div>
                <h1 className = "text-2xl font-bold text-white tracking-tight">CineMatch</h1>
                <p className = "text-sm mt-1" style = {{color: '#71717a'}}>Personalized movie recommendations</p>
            </div>

            {/* card */}
            <div className = "login-card w-full" style = {{maxWidth: '384px'}}>

                {/* tab switcher */}
                <div className = "login-tab-tray">
                    <div className = "login-tab-inner">
                        {['login', 'register'].map((t) => (
                            <button
                                key = {t}
                                onClick = {() => handleTabSwitch(t)}
                                className = {`login-tab${tab === t ? ' active' : ''}`}
                            >
                                {t === 'login' ? 'Sign In' : 'Create Account'}
                            </button>
                        ))}
                    </div>
                </div>

                {/* form */}
                <form onSubmit = {handleSubmit} className = "login-form">

                    <div className = "login-field">
                        <label className = "login-label">Username</label>
                        <input
                            type = "text"
                            value = {username}
                            onChange = {(e) => setUsername(e.target.value)}
                            required
                            placeholder = "Enter your username"
                            className = "login-input"
                        />
                    </div>

                    <div className = "login-field">
                        <label className = "login-label">Password</label>
                        <input
                            type = "password"
                            value = {password}
                            onChange = {(e) => setPassword(e.target.value)}
                            required
                            placeholder = "Enter your password"
                            className = "login-input"
                        />
                    </div>

                    {tab === 'register' && (
                        <div className = "login-field">
                            <label className = "login-label">MovieLens User ID</label>
                            <input
                                type = "number"
                                value = {userId}
                                onChange = {(e) => setUserId(e.target.value)}
                                required
                                min = "1"
                                max = "610"
                                placeholder = "Enter a number from 1 to 610"
                                className = "login-input"
                            />
                            <p className = "login-hint">
                                Links your account to an existing MovieLens user and their ratings history.
                            </p>
                        </div>
                    )}

                    {error && (
                        <div className="login-error">{error}</div>
                    )}

                    <button
                        type = "submit"
                        disabled = {loading}
                        className = "login-btn"
                    >
                        {loading ? 'Please wait...' : tab === 'login' ? 'Sign In' : 'Create Account'}
                    </button>

                </form>
            </div>
        </div>
    )
}

export default LoginPage
