from typing import List
from pydantic import BaseModel

# API Response Models (Pydantic)

class MovieRecommendation(BaseModel):
    movieId: int
    title: str
    genres: str

class RecommendationResponse(BaseModel):
    userId: int
    recommendations: List[MovieRecommendation]

class HealthCheckResponse(BaseModel):
    status: str