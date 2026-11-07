from dotenv import load_dotenv
import os

load_dotenv()

# Uses Docker networking defaults
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://recsys_user:recsys_password@localhost:5432/recsys_db")
MODEL_PATH = os.getenv("MODEL_PATH", "src/model/hybrid_two_tower.pth")