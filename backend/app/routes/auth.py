from passlib.context import CryptContext
from jose import jwt, JWTError
from datetime import datetime, timedelta
from fastapi import APIRouter, HTTPException, Depends
from fastapi.security import OAuth2PasswordBearer
from config import settings
from data.models import Account
from db import get_db

router = APIRouter(prefix = "/api/auth", tags = ["auth"])
pwd_context = CryptContext(schemes = ["bcrypt"], deprecated = "auto")
oauth2_scheme = OAuth2PasswordBearer(tokenUrl = "/api/auth/login")

###########################
# helper funcs
def hash_password(password: str) -> str:
    return pwd_context.hash(password)

def verify_password(plain: str, hashed: str) -> bool:
    return pwd_context.verify(plain, hashed)

def create_access_token(data: dict) -> str:
    to_encode = data.copy()
    expire = datetime.utcnow() + timedelta(hours = settings.token_expire_hours)
    to_encode["exp"] = expire
    
    return jwt.encode(to_encode, settings.secret_key, algorithm = "HS256")

def get_current_user(token: str = Depends(oauth2_scheme), db = Depends(get_db)) -> Account:
    credentials_error = HTTPException(status_code = 401, detail = "Invalid or expired token")
    
    try:
        payload = jwt.decode(token, settings.secret_key, algorithms = ["HS256"])
        username: str = payload.get("sub")

        if username is None:
            raise credentials_error
        
    except JWTError:
        raise credentials_error
    
    account = db.query(Account).filter(Account.username == username).first()
    if account is None:
        raise credentials_error
    
    return account
    
    






