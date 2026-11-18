import torch
import torch.nn.functional as F
from fastapi import APIRouter, HTTPException, Query, Depends, Request
from sqlmodel import Session, select

from src.db.database import get_session
from src.db.schemas import User, Movie, Rating
from src.models import (
    RecommendationResponse,
    MovieRecommendation, HealthCheckResponse, DemographicRequest,
    UserTopRatedResponse, RatedMovie
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
router = APIRouter()


@router.get("/health", response_model=HealthCheckResponse, tags=["Diagnostics"])
def healthcheck():
    """Verify the service is up and running."""
    return {"status": "ok"}


@router.get("/users/{user_id}/top-rated", response_model=UserTopRatedResponse, tags=["Users"])
def get_user_top_rated(
        user_id: int,
        top_k: int = Query(10, ge=1, le=100),
        db: Session = Depends(get_session)
):
    """Retrieve the top k movies a specific user has already rated."""
    user = db.get(User, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    # Perform a SQL JOIN to fetch rating values along with movie details, ordered descending
    statement = (
        select(Rating, Movie)
        .join(Movie, Rating.movie_id == Movie.movie_id)
        .where(Rating.user_id == user_id)
        .order_by(Rating.rating.desc())
        .limit(top_k)
    )

    results = db.exec(statement).all()

    top_rated = [
        RatedMovie(
            movieId=movie.movie_id,
            title=movie.title,
            genres=movie.genres,
            rating=rating.rating
        )
        for rating, movie in results
    ]

    return UserTopRatedResponse(userId=user_id, top_rated=top_rated)


@router.get("/recommendations/{user_id}", response_model=RecommendationResponse, tags=["Recommendations"])
def get_recommendations(
        request: Request,
        user_id: int,
        top_k: int = Query(10, ge=1, le=1000),
        db: Session = Depends(get_session)
):
    """Retrieve personalized recommendations for an existing user."""
    user = db.get(User, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    # Fetch movies already rated by user to exclude them
    watched_query = select(Rating.movie_id).where(Rating.user_id == user_id)
    seen_movie_ids = set(db.exec(watched_query).all())

    # Model Inference
    u_idx_t = torch.tensor([user.user_idx], dtype=torch.long).to(device)
    gender_t = torch.tensor([user.gender_idx], dtype=torch.long).to(device)
    age_t = torch.tensor([user.age_idx], dtype=torch.long).to(device)
    occ_t = torch.tensor([user.occ_idx], dtype=torch.long).to(device)

    # Access model state loaded by FastAPI lifespan
    model = request.app.state.model
    index = request.app.state.index
    idx2movie_id = request.app.state.idx2movie_id

    # Get User Vector
    with torch.no_grad():
        query_vector = model.user_tower(u_idx_t, gender_t, age_t, occ_t).cpu().numpy()

    # HNSW Search (fetching extra to account for filtering already seen items)
    buffer_size = top_k + len(seen_movie_ids) + 20
    distances, indices = index.search(query_vector, k=buffer_size)

    recs = []
    for item_idx in indices[0]:
        # HNSW might return -1 if it can't find enough neighbors
        if item_idx == -1:
            continue
        movie_id = idx2movie_id[item_idx]
        if movie_id not in seen_movie_ids:
            recs.append(movie_id)
        if len(recs) == top_k:
            break

    # Resolve final metadata from DB
    rec_movies = db.exec(select(Movie).where(Movie.movie_id.in_(recs))).all()
    movie_map = {m.movie_id: m for m in rec_movies}

    # Preserve order returned by FAISS
    formatted_recs = [
        MovieRecommendation(
            movieId=m_id,
            title=movie_map[m_id].title,
            genres=movie_map[m_id].genres,
            avgRating=movie_map[m_id].avg_rating,
            ratingCount=movie_map[m_id].rating_count
        )
        for m_id in recs if m_id in movie_map
    ]

    return RecommendationResponse(userId=user_id, recommendations=formatted_recs)


@router.post("/recommendations/demographics", response_model=RecommendationResponse, tags=["Recommendations"])
def get_recommendations_by_demographics(
        request: Request,
        demographics: DemographicRequest,
        top_k: int = Query(10, ge=1, le=1000),
        db: Session = Depends(get_session)
):
    """Cold-start recommendations based on demographic segments."""
    # Map raw demographic inputs to the exact integer categories used in training
    if demographics.gender not in ["F", "M"]:
        raise HTTPException(status_code=400, detail="Gender must be 'F' or 'M'")

    age_map = {1: 0, 18: 1, 25: 2, 35: 3, 45: 4, 50: 5, 56: 6}
    if demographics.age not in age_map:
        raise HTTPException(status_code=400, detail=f"Age must be one of {list(age_map.keys())}")

    gender_idx = 0 if demographics.gender == "F" else 1
    age_idx = age_map[demographics.age]
    occ_idx = demographics.occupation

    model = request.app.state.model
    index = request.app.state.index
    idx2movie_id = request.app.state.idx2movie_id

    with torch.no_grad():
        # Extract specific demographic embeddings
        g = model.user_tower.gender_emb(torch.tensor([gender_idx], dtype=torch.long).to(device))
        a = model.user_tower.age_emb(torch.tensor([age_idx], dtype=torch.long).to(device))
        o = model.user_tower.occ_emb(torch.tensor([occ_idx], dtype=torch.long).to(device))

        # Calculate "Average User" embedding to stand in for the missing ID
        mean_u_emb = model.user_tower.user_emb.weight.mean(dim=0, keepdim=True)

        # Concatenate and pass through the MLP manually
        x = torch.cat([mean_u_emb, g, a, o], dim=-1)
        query_vector = F.normalize(model.user_tower.mlp(x), p=2, dim=-1).cpu().numpy()

    # Search FAISS (No need to filter "seen" movies since the user is anonymous)
    distances, indices = index.search(query_vector, k=top_k)
    recs = [idx2movie_id[idx] for idx in indices[0] if idx != -1]

    rec_movies = db.exec(select(Movie).where(Movie.movie_id.in_(recs))).all()
    movie_map = {m.movie_id: m for m in rec_movies}

    formatted_recs = [
        MovieRecommendation(
            movieId=m_id,
            title=movie_map[m_id].title,
            genres=movie_map[m_id].genres,
            avgRating=movie_map[m_id].avg_rating,
            ratingCount=movie_map[m_id].rating_count
        )
        for m_id in recs if m_id in movie_map
    ]

    return RecommendationResponse(userId=None, recommendations=formatted_recs)