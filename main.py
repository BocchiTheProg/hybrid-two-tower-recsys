import os
import logging
from contextlib import asynccontextmanager

import numpy as np
import torch
import faiss
from fastapi import FastAPI
from sqlmodel import Session, select
from sentence_transformers import SentenceTransformer

from src.config import MODEL_PATH
from src.db.database import engine
from src.db.schemas import User, Movie
from src.model.model import TwoTowerModel
from src.routers import router

# Configure basic logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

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

        # Build FAISS HNSW Index (Production Grade ANNS)
        # Using METRIC_INNER_PRODUCT because vectors are L2 Normalized (equivalent to Cosine Sim)
        embedding_dim = item_embs_np.shape[1]
        M = 32  # Number of neighbors for HNSW graph
        index = faiss.IndexHNSWFlat(embedding_dim, M, faiss.METRIC_INNER_PRODUCT)
        index.add(item_embs_np)
        logger.info(f"FAISS HNSW Index built with {index.ntotal} items.")

        # Create fast mapping to translate FAISS item_idx back to movie_id
        idx2movie_id = {m.item_idx: m.movie_id for m in movies}

        # Attach the initialized states to the app object for the router to consume
        app.state.model = model
        app.state.index = index
        app.state.idx2movie_id = {m.item_idx: m.movie_id for m in movies}

    logger.info("Application startup complete.")
    yield

    # Clean up state on shutdown
    if hasattr(app.state, 'model'):
        del app.state.model
    if hasattr(app.state, 'index'):
        del app.state.index
    if hasattr(app.state, 'idx2movie_id'):
        del app.state.idx2movie_id
    logger.info("Application shutdown complete.")


app = FastAPI(
    title="Hybrid Two-Tower Recommender API",
    description="Microservice providing personalized movie recommendations using FAISS vector search.",
    version="1.0.0",
    lifespan=lifespan
)

# Bind the separated endpoints to the main application
app.include_router(router)