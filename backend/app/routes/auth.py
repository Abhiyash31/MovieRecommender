from passlib.context import CryptContext
from pydantic import BaseModel
from jose import jwt, JWTError
from datetime import datetime, timedelta
from fastapi import APIRouter, HTTPException, Depends
from fastapi.security import OAuth2PasswordBearer
from config import settings
from data.models import Account, User
from db import get_db, insert_one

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



class RegisterRequest(BaseModel):
    username: str
    password: str
    user_id: int


    
#routes

#returns {account_id, username, user_id}
@router.post("/register")
def register_user(body: RegisterRequest):
    db = None
    
    try:
        db = get_db()
        data = {}
        
        user_id = body.user_id
        username = body.username
        password = body.password
        
        rows = db.query(User).filter(User.user_id == user_id).all()
        if not rows:
            raise HTTPException(status_code = 404, detail = f"{user_id} not found")
        
        rows = db.query(Account).filter((Account.user_id == user_id) | (Account.username == username)).all()
        if rows:
            raise HTTPException(status_code = 409, detail = f"Username: {username} or ID: {user_id} already in Accounts")
        
        hashed = hash_password(password)
        account = Account(
            username = username,
            password_hash = hashed,
            user_id = user_id
        )
        
        insert_one(account)
        
        data = {
            "account_id" : account.account_id,
            "username" : username,
            "user_id" : user_id
        }
        
        return data
        
    except HTTPException:
        raise
    
    except Exception as e:
        raise HTTPException(status_code = 500, detail = f"Failed to register user {username}")
    
    finally:
        if db is not None:
            db.close()




