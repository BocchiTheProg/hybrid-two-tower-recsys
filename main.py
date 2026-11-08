import os
import logging
from contextlib import asynccontextmanager

import numpy as np
import torch
import faiss
from fastapi import FastAPI, HTTPException, Query, Depends
from sqlmodel import Session, select
from sentence_transformers import SentenceTransformer
import torch.nn.functional as F

from src.config import MODEL_PATH
from src.db.database import engine, get_session
from src.db.schemas import User, Movie, Rating
from src.models import RecommendationResponse, MovieRecommendation, HealthCheckResponse, DemographicRequest
from src.model.model import TwoTowerModel

# Configure basic logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global state to hold items needed during the application lifespan
app_state = {}
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Startup event: Loads CSVs, creates mappings, loads the PyTorch model,
    precomputes item embeddings, and populates the FAISS index.
    """
    logger.info(f"Starting application on device: {device}")

    with Session(engine) as session:
        # Fetch DB Metadata to dynamically size PyTorch embeddings
        users = session.exec(select(User)).all()
        movies = session.exec(select(Movie).order_by(Movie.item_idx)).all()

        if not users or not movies:
            logger.warning("Database is empty. Please run src.ingest script.")
            yield
            return

        num_users = max(u.user_idx for u in users) + 1
        num_items = max(m.item_idx for m in movies) + 1
        num_genders = len(set(u.gender_idx for u in users))
        num_age_groups = len(set(u.age_idx for u in users))
        num_occ_groups = len(set(u.occ_idx for u in users))

        # Reproduce genre vectors
        all_genres = set()
        for m in movies:
            all_genres.update(m.genres.split('|'))
        genre2idx = {g: i for i, g in enumerate(sorted(all_genres))}
        num_genres = len(genre2idx)

        # Initialize and Load Model
        model = TwoTowerModel(
            num_users=num_users, num_genders=num_genders, num_age_groups=num_age_groups,
            num_occ_groups=num_occ_groups, num_items=num_items, num_genres=num_genres, out_dim=128
        ).to(device)

        if os.path.exists(MODEL_PATH):
            model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
            logger.info("Loaded PyTorch model weights.")
        model.eval()

        # Compute Item Embeddings for FAISS
        logger.info("Computing catalog item embeddings...")
        text_model = SentenceTransformer('all-MiniLM-L6-v2').to(device)

        def get_multi_hot(g_str):
            vec = np.zeros(num_genres, dtype=np.float32)
            for g in g_str.split('|'):
                if g in genre2idx:
                    vec[genre2idx[g]] = 1.0
            return vec

        titles = [m.title_clean for m in movies]
        catalog_titles = text_model.encode(titles, convert_to_tensor=True, device=device)
        catalog_item_idx = torch.tensor([m.item_idx for m in movies], dtype=torch.long).to(device)
        catalog_genres = torch.tensor(np.stack([get_multi_hot(m.genres) for m in movies]), dtype=torch.float32).to(
            device)

        with torch.no_grad():
            item_embs_np = model.item_tower(catalog_item_idx, catalog_genres, catalog_titles).cpu().numpy()

        # Build FAISS HNSW Index (Production Grade ANN)
        # Using METRIC_INNER_PRODUCT because vectors are L2 Normalized (equivalent to Cosine Sim)
        embedding_dim = item_embs_np.shape[1]
        M = 32  # Number of neighbors for HNSW graph
        index = faiss.IndexHNSWFlat(embedding_dim, M, faiss.METRIC_INNER_PRODUCT)
        index.add(item_embs_np)
        logger.info(f"FAISS HNSW Index built with {index.ntotal} items.")

        # Create fast mapping to translate FAISS item_idx back to movie_id
        idx2movie_id = {m.item_idx: m.movie_id for m in movies}

        app_state.update({
            'model': model,
            'index': index,
            'idx2movie_id': idx2movie_id
        })

    logger.info("Application startup complete.")
    yield

    # Teardown logic
    app_state.clear()
    logger.info("Application shutdown complete.")


app = FastAPI(
    title="Hybrid Two-Tower Recommender API",
    description="Microservice providing personalized movie recommendations using FAISS vector search.",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/health", response_model=HealthCheckResponse, tags=["Diagnostics"])
def healthcheck():
    """Verify the service is up and running."""
    return {"status": "ok"}


@app.get("/recommendations/{user_id}", response_model=RecommendationResponse, tags=["Recommendations"])
def get_recommendations(
        user_id: int,
        top_k: int = Query(10, ge=1, le=100, description="Number of recommendations to retrieve"),
        db: Session = Depends(get_session)
):
    """Retrieve top_k personalized movie recommendations for a given user."""
    user = db.get(User, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    # Fetch movies already rated by user to exclude them
    watched_query = select(Rating.movie_id).where(Rating.user_id == user_id)
    seen_movie_ids = set(db.exec(watched_query).all())

    model = app_state['model']

    # Model Inference
    u_idx_t = torch.tensor([user.user_idx], dtype=torch.long).to(device)
    gender_t = torch.tensor([user.gender_idx], dtype=torch.long).to(device)
    age_t = torch.tensor([user.age_idx], dtype=torch.long).to(device)
    occ_t = torch.tensor([user.occ_idx], dtype=torch.long).to(device)

    # Get User Vector
    with torch.no_grad():
        query_vector = model.user_tower(u_idx_t, gender_t, age_t, occ_t).cpu().numpy()

    # HNSW Search (fetching extra to account for filtering already seen items)
    buffer_size = top_k + len(seen_movie_ids) + 20
    distances, indices = app_state['index'].search(query_vector, k=buffer_size)

    recs = []
    for item_idx in indices[0]:
        # HNSW might return -1 if it can't find enough neighbors
        if item_idx == -1:
            continue

        movie_id = app_state['idx2movie_id'][item_idx]
        if movie_id not in seen_movie_ids:
            recs.append(movie_id)
        if len(recs) == top_k:
            break

    # Resolve final metadata from DB
    rec_movies = db.exec(select(Movie).where(Movie.movie_id.in_(recs))).all()
    movie_map = {m.movie_id: m for m in rec_movies}

    # Preserve order returned by FAISS
    formatted_recs = [
        MovieRecommendation(movieId=m_id, title=movie_map[m_id].title, genres=movie_map[m_id].genres)
        for m_id in recs if m_id in movie_map
    ]

    return RecommendationResponse(userId=user_id, recommendations=formatted_recs)


@app.post("/recommendations/demographics", response_model=RecommendationResponse, tags=["Recommendations"])
def get_recommendations_by_demographics(
        request: DemographicRequest,
        db: Session = Depends(get_session)
):
    """Cold-start recommendations based on demographic segments."""

    print("Hello")
    # Map raw demographic inputs to the exact integer categories used in training
    if request.gender not in ["F", "M"]:
        raise HTTPException(status_code=400, detail="Gender must be 'F' or 'M'")

    age_map = {1: 0, 18: 1, 25: 2, 35: 3, 45: 4, 50: 5, 56: 6}
    if request.age not in age_map:
        raise HTTPException(status_code=400, detail=f"Age must be one of {list(age_map.keys())}")

    gender_idx = 0 if request.gender == "F" else 1
    age_idx = age_map[request.age]
    occ_idx = request.occupation

    model = app_state['model']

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
    distances, indices = app_state['index'].search(query_vector, k=request.top_k)
    print(indices[0])

    recs = [app_state['idx2movie_id'][idx] for idx in indices[0] if idx != -1]

    rec_movies = db.exec(select(Movie).where(Movie.movie_id.in_(recs))).all()
    movie_map = {m.movie_id: m for m in rec_movies}

    formatted_recs = [
        MovieRecommendation(movieId=m_id, title=movie_map[m_id].title, genres=movie_map[m_id].genres)
        for m_id in recs if m_id in movie_map
    ]

    return RecommendationResponse(userId=None, recommendations=formatted_recs)