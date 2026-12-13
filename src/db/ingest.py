import pandas as pd
import re
from sqlmodel import SQLModel, Session, select

from src.db.database import engine
from src.db.schemas import User


def clean_title(title: str) -> str:
    return re.sub(r'\s*\(\d{4}\)\s*$', '', title).strip()


def ingest_data():
    print("Creating database tables...")
    SQLModel.metadata.create_all(engine)

    # Only ingest if DB is empty
    with Session(engine) as session:
        if session.exec(select(User)).first():
            print("Database already populated. Skipping ingestion.")
            return

    print("Loading CSVs...")
    users_df = pd.read_csv('data/users.csv').drop('zip', axis=1, errors='ignore')
    movies_df = pd.read_csv('data/movies.csv')
    ratings_df = pd.read_csv('data/ratings.csv')

    # Mappings
    unique_users = users_df['userId'].unique()
    unique_movies = movies_df['movieId'].unique()
    user2idx = {user_id: idx for idx, user_id in enumerate(unique_users)}
    item2idx = {item_id: idx for idx, item_id in enumerate(unique_movies)}

    # Process Users
    print("Processing Users...")
    users_df['user_idx'] = users_df['userId'].map(user2idx)
    users_df['gender_idx'] = users_df['gender'].astype('category').cat.codes
    users_df['age_idx'] = users_df['age'].astype('category').cat.codes
    users_df['occ_idx'] = users_df['occupation'].astype('category').cat.codes

    users_db_df = users_df[['userId', 'user_idx', 'gender_idx', 'age_idx', 'occ_idx']].rename(
        columns={'userId': 'user_id'})

    # Process Movies
    print("Processing Movies...")
    movies_df['item_idx'] = movies_df['movieId'].map(item2idx)
    movies_df['title_clean'] = movies_df['title'].apply(clean_title)

    # Pre-calculate movie rating statistics (average rating and total count)
    movie_stats = ratings_df.groupby('movieId')['rating'].agg(
        avg_rating='mean',
        rating_count='count'
    ).reset_index()

    movies_df = movies_df.merge(movie_stats, on='movieId', how='left')
    movies_df['avg_rating'] = movies_df['avg_rating'].round(2).fillna(0.0)
    movies_df['rating_count'] = movies_df['rating_count'].fillna(0).astype(int)
    movies_db_df = movies_df[['movieId', 'item_idx', 'title', 'title_clean', 'genres', 'avg_rating', 'rating_count']].rename(
        columns={'movieId': 'movie_id'})

    # Process Ratings
    print("Processing Ratings...")
    ratings_db_df = ratings_df[['userId', 'movieId', 'rating']].rename(
        columns={'userId': 'user_id', 'movieId': 'movie_id'})

    # Insert into PostgreSQL using pandas for batch speed
    print("Inserting data into PostgreSQL...")
    users_db_df.to_sql('user', con=engine, if_exists='append', index=False)
    movies_db_df.to_sql('movie', con=engine, if_exists='append', index=False)
    ratings_db_df.to_sql('rating', con=engine, if_exists='append', index=False)

    print("Data ingestion complete!")


if __name__ == "__main__":
    ingest_data()