import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom'
import ProtectedRoute from './components/ProtectedRoute.jsx'
import LoginPage from './pages/LoginPage.jsx'
import DashboardPage from './pages/DashboardPage.jsx'

function App() {
    return (
        <BrowserRouter>
            <Routes>
                <Route path = "/login" element = {<LoginPage />} />

                <Route element = {<ProtectedRoute />}>
                    <Route path = "/dashboard" element = {<DashboardPage />} />
                </Route>
                
                <Route path = "/" element = {<Navigate to = "/dashboard" replace />} />
            </Routes>
        </BrowserRouter>
    )
}

export default App
