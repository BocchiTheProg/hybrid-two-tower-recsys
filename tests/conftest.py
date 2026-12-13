import pytest
import torch
import numpy as np
from unittest.mock import MagicMock
from fastapi.testclient import TestClient
from contextlib import asynccontextmanager
from sqlmodel import SQLModel, Session, create_engine
from sqlmodel.pool import StaticPool

# Setup in-memory SQLite for testing
DATABASE_URL = "sqlite:///:memory:"
engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},
    poolclass=StaticPool
)
import src.db.database
src.db.database.engine = engine

from main import app
from src.db.database import get_session
from src.db.schemas import User, Movie, Rating

# Dummy lifespan context manager
@asynccontextmanager
async def noop_lifespan(app):
    yield


@pytest.fixture(name="session")
def session_fixture():
    SQLModel.metadata.create_all(engine)
    with Session(engine) as session:
        # Insert dummy data for testing API
        user = User(user_id=1, user_idx=0, gender_idx=0, age_idx=2, occ_idx=12)
        movie1 = Movie(movie_id=101, item_idx=0, title="The Matrix", title_clean="The Matrix", genres="Action|Sci-Fi")
        movie2 = Movie(movie_id=102, item_idx=1, title="Toy Story", title_clean="Toy Story",
                       genres="Animation|Children|Comedy")
        rating = Rating(user_id=1, movie_id=101, rating=5.0)

        session.add(user)
        session.add(movie1)
        session.add(movie2)
        session.add(rating)
        session.commit()

        yield session

    SQLModel.metadata.drop_all(engine)


@pytest.fixture(name="client")
def client_fixture(session: Session):

    # Disable app lifespan execution
    original_lifespan = app.router.lifespan_context
    app.router.lifespan_context = noop_lifespan

    # Override the DB dependency
    def get_session_override():
        with Session(engine) as request_session:
            yield request_session

    app.dependency_overrides[get_session] = get_session_override

    # Mock the ML components to bypass PyTorch/FAISS computation
    # Create a real 2D PyTorch tensor so PyTorch functions work
    mock_tensor = torch.tensor([[0.1, 0.2]], dtype=torch.float32)

    mock_model = MagicMock()
    mock_model.user_tower.return_value = mock_tensor

    # Mocks for the demographic cold-start endpoint
    mock_model.user_tower.gender_emb.return_value = mock_tensor
    mock_model.user_tower.age_emb.return_value = mock_tensor
    mock_model.user_tower.occ_emb.return_value = mock_tensor
    mock_model.user_tower.user_emb.weight.mean.return_value = mock_tensor
    mock_model.user_tower.mlp.return_value = mock_tensor

    mock_index = MagicMock()

    # Simulate FAISS returning a distance and the item_idx
    mock_index.search.return_value = (np.array([[0.9]]), np.array([[1]]))

    app.state.model = mock_model
    app.state.index = mock_index
    app.state.idx2movie_id = {0: 101, 1: 102}

    # Yield the TestClient
    with TestClient(app) as client:
        yield client

    app.dependency_overrides.clear()
    app.router.lifespan_context = original_lifespan