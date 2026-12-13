from typing import Optional
from sqlmodel import SQLModel, Field

# Database Models (SQLModel)

class User(SQLModel, table=True):
    user_id: int = Field(primary_key=True)
    user_idx: int
    gender_idx: int
    age_idx: int
    occ_idx: int

class Movie(SQLModel, table=True):
    movie_id: int = Field(primary_key=True)
    item_idx: int = Field(index=True)
    title: str
    title_clean: str
    genres: str
    avg_rating: float = Field(default=0.0)
    rating_count: int = Field(default=0)

class Rating(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    user_id: int = Field(index=True, foreign_key="user.user_id")
    movie_id: int = Field(index=True, foreign_key="movie.movie_id")
    rating: float