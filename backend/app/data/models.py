#Defines the database table structures like users, movies, ratings, neighbors, etc.

from typing import Optional, Dict, List
from datetime import datetime
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy import String, Float, Integer, DateTime, ForeignKey


class Base(DeclarativeBase):
    pass


#############################################################################################################################
# CORE TABLES
#

#users(user_id PK)
class User(Base):
    __tablename__ = "users"
    user_id: Mapped[int] = mapped_column(primary_key = True)

#accounts(account_id PK, username, password_hash, user_id FK (users)
class Account(Base):
    __tablename__ = "accounts"
    account_id: Mapped[int] = mapped_column(Integer, primary_key = True, autoincrement = True)
    username: Mapped[str] = mapped_column(String, unique = True)
    password_hash: Mapped[str] = mapped_column(String)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.user_id"), unique = True)

#movies(movie_id PK, title, release_year)
class Movie(Base):
    __tablename__ = "movies"
    movie_id: Mapped[int] = mapped_column(primary_key = True)
    title: Mapped[str] = mapped_column(String)
    release_year: Mapped[Optional[int]] = mapped_column(Integer, nullable = True)
    
#movie_genres(movie_id, genre, PK(movie_id, genre))
class Genre(Base):
    __tablename__ = "movie_genres"
    movie_id: Mapped[int] = mapped_column(ForeignKey("movies.movie_id"), primary_key = True)
    genre: Mapped[str] = mapped_column(String, primary_key = True)
    
        
#ratings(user_id, movie_id, rating, rated_at, PK(user_id,movie_id))
class Rating(Base):
    __tablename__ = "ratings"
    user_id: Mapped[int] = mapped_column(ForeignKey("users.user_id"), primary_key = True, index = True)
    movie_id: Mapped[int] = mapped_column(ForeignKey("movies.movie_id"), primary_key = True, index = True)
    rating: Mapped[float] = mapped_column(Float)
    rated_at: Mapped[datetime] = mapped_column(DateTime, index = True)
    

#tags(user_id, movie_id, tag, tagged_at)
class Tag(Base):
    __tablename__ = "tags"
    id: Mapped[int] = mapped_column(Integer, primary_key = True, autoincrement = True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.user_id"))
    movie_id: Mapped[int] = mapped_column(ForeignKey("movies.movie_id"))
    tag: Mapped[str] = mapped_column(String)
    tagged_at: Mapped[datetime] = mapped_column(DateTime)

#movie_links(movie_id, imdb_id, tmdb_id)
class Link(Base):
    __tablename__ = "movie_links"
    movie_id: Mapped[int] = mapped_column(ForeignKey("movies.movie_id"), primary_key = True)
    imdb_id: Mapped[Optional[int]] = mapped_column(Integer, nullable = True)
    tmdb_id: Mapped[Optional[int]] = mapped_column(Integer, nullable = True)
    


#############################################################################################################################
# Statistics
#

#user_stats(user_id, rating_count, mean_rating, std_rating)
class UserStat(Base):
    __tablename__ = "user_stats"
    user_id: Mapped[int] = mapped_column(ForeignKey("users.user_id"), primary_key = True)
    rating_count: Mapped[int] = mapped_column(Integer)
    mean_rating: Mapped[float] = mapped_column(Float)
    std_rating: Mapped[float] = mapped_column(Float)
    

#item_stats(movie_id, rating_count, mean_rating, std_rating)
class ItemStat(Base):
    __tablename__ = "item_stats"
    movie_id: Mapped[int] = mapped_column(ForeignKey("movies.movie_id"), primary_key = True)
    rating_count: Mapped[int] = mapped_column(Integer)
    mean_rating: Mapped[float] = mapped_column(Float)
    std_rating: Mapped[float] = mapped_column(Float)




#############################################################################################################################
# similarity tables for faster computes

#user_neighbors(user_id, neighbor_user_id, similarity, overlap_count, rank), pk(user_id, neighbor_user_id)
class UserNeighbor(Base):
    __tablename__ = "user_neighbors"
    user_id: Mapped[int] = mapped_column(ForeignKey("users.user_id"), primary_key = True, index = True)
    neighbor_user_id: Mapped[int] = mapped_column(ForeignKey("users.user_id"), primary_key = True)
    similarity: Mapped[float] = mapped_column(Float)
    overlap_count: Mapped[int] = mapped_column(Integer)
    rank: Mapped[int] = mapped_column(Integer)
    
    
#item_neighbors(movie_id, neighbor_movie_id, similarity, overlap_count, rank), pk(movie_id, neighbor_movie_id)
class ItemNeighbor(Base):
    __tablename__ = "item_neighbors"
    movie_id: Mapped[int] = mapped_column(ForeignKey("movies.movie_id"), primary_key = True, index = True)
    neighbor_movie_id: Mapped[int] = mapped_column(ForeignKey("movies.movie_id"), primary_key = True)
    similarity: Mapped[float] = mapped_column(Float)
    overlap_count: Mapped[int] = mapped_column(Integer)
    rank: Mapped[int] = mapped_column(Integer)


