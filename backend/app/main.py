import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routes import recommendations, neighbors, auth, ratings, movies

#to start
#python -m uvicorn app.main:app --reload

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins = ["http://localhost:5173", "http://localhost:5174"],
    allow_credentials = True,
    allow_methods = ["*"],
    allow_headers = ["*"],
)

app.include_router(recommendations.router)
app.include_router(neighbors.router)
app.include_router(auth.router)
app.include_router(ratings.router)
app.include_router(movies.router)

@app.get("/api/health")
def health():
    return {"status" : "ok"}
