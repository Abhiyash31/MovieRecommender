import { createContext, useContext, useState, useEffect } from "react";
import api from '../utils/api';

const AuthContext = createContext(null);

export function AuthProvider({children}) {
    const [user, setUser] = useState(null);
    const [token, setToken] = useState(null);


    // on start get token
    useEffect(() => {
        const storedToken = localStorage.getItem('token');
        if (storedToken) {
            setToken(storedToken);

            api.get('/api/auth/me')
                .then((res) => setUser(res.data))
                .catch(() => {
                    localStorage.removeItem('token');
                    setToken(null);
                });
        };
    }, []);


    const login = async (username, password) => {
        const res = await api.post('/api/auth/login', {username, password});
        const {access_token} = res.data;

        localStorage.setItem('token', access_token);
        setToken(access_token);

        const meRes = await api.get('/api/auth/me');
        setUser(meRes.data);
    };

    const logout = () => {
        localStorage.removeItem('token');
        setToken(null);
        setUser(null);
        window.location.href = '/login';
    };

    const register = async (username, password, userId) => {
        await api.post('/api/auth/register', {username, password, user_id: userId});
        await login(username, password);
    }

    return (
        <AuthContext.Provider value = {{user, token, login, logout, register}}>
            {children}
        </AuthContext.Provider>
    );
}

export function useAuth() {
    return useContext(AuthContext);
}