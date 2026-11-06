import os
import re
import logging
from contextlib import asynccontextmanager
from typing import List

import pandas as pd
import numpy as np
import torch
import faiss
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

from model.model import TwoTowerModel

# Configure basic logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global state to hold items needed during the application lifespan
app_state = {}
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Pydantic Schemas for Response Validation
class MovieRecommendation(BaseModel):
    movieId: int
    title: str
    genres: str


class RecommendationResponse(BaseModel):
    userId: int
    recommendations: List[MovieRecommendation]


class HealthCheckResponse(BaseModel):
    status: str


def clean_title(title: str) -> str:
    return re.sub(r'\s*\(\d{4}\)\s*$', '', title).strip()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Startup event: Loads CSVs, creates mappings, loads the PyTorch model,
    precomputes item embeddings, and populates the FAISS index.
    """
    logger.info(f"Starting application on device: {device}")

    # Load Datasets
    try:
        users_df = pd.read_csv('../data/users.csv')
        movies_df = pd.read_csv('../data/movies.csv')
        ratings_df = pd.read_csv('../data/ratings.csv')
    except FileNotFoundError as e:
        logger.error("Data files not found. Ensure 'users.csv', 'movies.csv', and 'ratings.csv' are present.")
        raise e

    users_df = users_df.drop('zip', axis=1, errors='ignore')

    # Mappings
    unique_users = users_df['userId'].unique()
    unique_movies = movies_df['movieId'].unique()

    user2idx = {user_id: idx for idx, user_id in enumerate(unique_users)}
    item2idx = {item_id: idx for idx, item_id in enumerate(unique_movies)}
    idx2item = {idx: item_id for idx, item_id in enumerate(unique_movies)}

    users_df['user_idx'] = users_df['userId'].map(user2idx)
    users_df['gender_idx'] = users_df['gender'].astype('category').cat.codes
    users_df['age_idx'] = users_df['age'].astype('category').cat.codes
    users_df['occ_idx'] = users_df['occupation'].astype('category').cat.codes

    movies_df['item_idx'] = movies_df['movieId'].map(item2idx)

    all_genres = set()
    for genres in movies_df['genres'].str.split('|'):
        all_genres.update(genres)
    genre2idx = {g: i for i, g in enumerate(sorted(all_genres))}

    def get_multi_hot_genres(genres_str):
        vec = np.zeros(len(genre2idx), dtype=np.float32)
        for g in genres_str.split('|'):
            if g in genre2idx:
                vec[genre2idx[g]] = 1.0
        return vec

    movies_df['genre_vec'] = movies_df['genres'].apply(get_multi_hot_genres)
    movies_sorted = movies_df.sort_values('item_idx')
    movies_sorted['title_clean'] = movies_sorted['title'].apply(clean_title)

    # Create Model Infrastructure
    num_users = len(user2idx)
    num_items = len(item2idx)
    num_genders = len(set(users_df['gender_idx']))
    num_age_groups = len(set(users_df['age_idx']))
    num_occ_groups = len(set(users_df['occ_idx']))
    num_genres = len(genre2idx)

    model = TwoTowerModel(
        num_users=num_users,
        num_genders=num_genders,
        num_age_groups=num_age_groups,
        num_occ_groups=num_occ_groups,
        num_items=num_items,
        num_genres=num_genres,
        out_dim=128,
        temperature=0.05
    ).to(device)

    # Load pre-trained weights
    model_path = 'model/hybrid_two_tower.pth'
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        logger.info(f"Loaded model weights from {model_path}")
    else:
        logger.warning(f"Model file {model_path} not found. Using randomly initialized weights.")

    model.eval()

    # Generate Catalog Data for Item Embeddings
    logger.info("Loading SentenceTransformer for titles...")
    text_model = SentenceTransformer('all-MiniLM-L6-v2').to(device)

    logger.info("Precomputing item embeddings...")
    with torch.no_grad():
        catalog_titles = text_model.encode(
            movies_sorted['title_clean'].tolist(),
            convert_to_tensor=True,
            device=device
        )
        catalog_item_idx = torch.tensor(movies_sorted['item_idx'].values, dtype=torch.long).to(device)
        catalog_genres = torch.tensor(np.stack(movies_sorted['genre_vec'].values), dtype=torch.float32).to(device)

        item_embs_np = model.item_tower(catalog_item_idx, catalog_genres, catalog_titles).cpu().numpy()

    # Build FAISS Index
    embedding_dim = item_embs_np.shape[1]
    index = faiss.IndexFlatIP(embedding_dim)
    index.add(item_embs_np)
    logger.info(f"FAISS Index ready with {index.ntotal} items.")

    # Precompute watched items for efficient filtering
    # Group into native Python sets for fast O(1) lookup during inference
    watched_user_items = ratings_df.groupby("userId")["movieId"].apply(set).to_dict()

    # Make data accessible to endpoints
    app_state.update({
        'model': model,
        'index': index,
        'users_df': users_df.set_index("userId"),
        'movies_df': movies_df,
        'user2idx': user2idx,
        'idx2item': idx2item,
        'watched_user_items': watched_user_items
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
        top_k: int = Query(10, ge=1, le=100, description="Number of recommendations to retrieve")
):
    """Retrieve top_k personalized movie recommendations for a given user."""

    if user_id not in app_state['user2idx']:
        raise HTTPException(status_code=404, detail=f"User {user_id} not found in the catalog.")

    model = app_state['model']
    u_f = app_state['users_df'].loc[user_id]

    # Process User Features
    u_idx_t = torch.tensor([u_f['user_idx']], dtype=torch.long).to(device)
    gender_t = torch.tensor([u_f['gender_idx']], dtype=torch.long).to(device)
    age_t = torch.tensor([u_f['age_idx']], dtype=torch.long).to(device)
    occ_t = torch.tensor([u_f['occ_idx']], dtype=torch.long).to(device)

    # Get User Vector
    with torch.no_grad():
        query_vector = model.user_tower(u_idx_t, gender_t, age_t, occ_t).cpu().numpy()

    # FAISS Search (Fetch buffer to account for already seen items)
    # Using top_k + 100 ensures we don't run out of candidates if a user has rated many movies
    buffer_size = top_k + 100
    distances, indices = app_state['index'].search(query_vector, k=buffer_size)

    # Filter out items the user has already rated
    seen_items = app_state['watched_user_items'].get(user_id, set())

    recs = []
    for idx in indices[0]:
        item_id = app_state['idx2item'][idx]
        if item_id not in seen_items:
            recs.append(item_id)
        if len(recs) == top_k:
            break

    # Fetch Movie Metadata
    movies_df = app_state['movies_df']
    recommended_movies = movies_df[movies_df["movieId"].isin(recs)].copy()

    # Ensure the dataframe is sorted by the recommendation order
    recommended_movies['rec_order'] = recommended_movies['movieId'].apply(lambda x: recs.index(x))
    recommended_movies = recommended_movies.sort_values('rec_order')

    formatted_recs = [
        MovieRecommendation(
            movieId=row["movieId"],
            title=row["title"],
            genres=row["genres"]
        )
        for _, row in recommended_movies.iterrows()
    ]

    return RecommendationResponse(userId=user_id, recommendations=formatted_recs)