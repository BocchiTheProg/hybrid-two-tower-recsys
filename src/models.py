from typing import Optional, List
from pydantic import BaseModel, Field

# API Response and Request Models (Pydantic)

class MovieRecommendation(BaseModel):
    movieId: int
    title: str
    genres: str
    avgRating: float
    ratingCount: int

class RecommendationResponse(BaseModel):
    userId: Optional[int] = None  # Optional to support anonymous users
    recommendations: List[MovieRecommendation]

class HealthCheckResponse(BaseModel):
    status: str

class DemographicRequest(BaseModel):
    gender: str = Field(..., description="'F' or 'M'")
    age: int = Field(..., description="1, 18, 25, 35, 45, 50, or 56")
    occupation: int = Field(..., ge=0, le=20, description="0-20 mapping to occupations")
    top_k: int = Field(10, ge=1, le=100)

class RatedMovie(BaseModel):
    movieId: int
    title: str
    genres: str
    rating: float

class UserTopRatedResponse(BaseModel):
    userId: int
    top_rated: List[RatedMovie]