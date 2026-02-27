import bcrypt
from pydantic import BaseModel
from jose import jwt, JWTError
from datetime import datetime, timedelta
from fastapi import APIRouter, HTTPException, Depends
from fastapi.security import OAuth2PasswordBearer
from config import settings
from data.models import Account, User
from db import get_db

router = APIRouter(prefix = "/api/auth", tags = ["auth"])
oauth2_scheme = OAuth2PasswordBearer(tokenUrl = "/api/auth/login")

#################################################################################
# helper funcs

def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()

def verify_password(plain: str, hashed: str) -> bool:
    return bcrypt.checkpw(plain.encode(), hashed.encode())


#must contain "sub" : username, "user_id" : user_id
def create_access_token(data: dict) -> str: 
    to_encode = data.copy()
    expire = datetime.utcnow() + timedelta(hours = settings.token_expire_hours)
    to_encode["exp"] = expire
    
    return jwt.encode(to_encode, settings.secret_key, algorithm = "HS256")

# use on routes that required user to be logged in (/me, /logout)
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

#################################################################################
# Body models

class RegisterRequest(BaseModel):
    username: str
    password: str
    user_id: int
    
class LoginRequest(BaseModel):
    username: str
    password: str


    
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

        db.add(account)
        db.commit()
        db.refresh(account)

        data = {
            "account_id" : account.account_id,
            "username" : username,
            "user_id" : user_id
        }
        
        return data
        
    except HTTPException:
        raise
    
    except Exception as e:
        raise HTTPException(status_code = 500, detail = f"Failed to register user, error = {str(e)}")
    
    finally:
        if db is not None:
            db.close()



#return {access_token, token_type: "bearer", user_id}
@router.post("/login")
def login_user(body: LoginRequest):
    db = None
    
    try:
        db = get_db()
        data = {}
        
        username = body.username
        password = body.password
        
        account = db.query(Account).filter(Account.username == username).first()
        #print(f"[login] username={username!r} account_found={account is not None}")
        if not account:
            raise HTTPException(status_code = 401, detail = f"Failed to locate user information: {username}")

        pw_ok = verify_password(password, account.password_hash)
        fresh_hash = hash_password(password)
        fresh_ok = verify_password(password, fresh_hash)
        
        #print(f"[login] db_hash={account.password_hash!r}")
        #print(f"[login] pw_ok={pw_ok}  fresh_hash_ok={fresh_ok}")
        #print(f"[login] db_hash_bytes={account.password_hash.encode()!r}")
        #print(f"[login] db_hash_len={len(account.password_hash)}")
        
        if not pw_ok:
            raise HTTPException(status_code = 401, detail = f"Failed to validate information of user: {username}")

        token = create_access_token({"sub": account.username, "user_id": account.user_id})

        data = {
            "access_token" : token,
            "token_type" : "bearer",
            "user_id" : account.user_id
        }
        
        return data
        
    except HTTPException:
        raise
    
    except Exception as e:
        raise HTTPException(status_code = 500, detail = f"Failed to login user, error: {str(e)}")
    
    finally:
        if db is not None:
            db.close()
            
            
@router.get("/me")
def get_me(current_user: Account = Depends(get_current_user)):
    data = {
        "account_id" : current_user.account_id,
        "username" : current_user.username,
        "user_id" : current_user.user_id
    }
    
    return data


@router.post("/logout")
def logout_user(current_user: Account = Depends(get_current_user)):
    return {"message" : "logged out"}