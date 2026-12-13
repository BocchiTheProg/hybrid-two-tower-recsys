import os
import re
import requests
import streamlit as st

# Configuration
API_URL = os.getenv("API_URL", "http://localhost:8000")

# Setup Page
st.set_page_config(page_title="Movie Recommender", page_icon="🍿", layout="wide")

# CSS for Movie Cards
st.markdown("""
<style>
    .movie-card {
        background-color: #1e1e2e;
        border-radius: 10px;
        padding: 15px;
        margin-bottom: 15px;
        border-left: 5px solid #ff4b4b;
        color: white;
    }
    .movie-title {
        font-size: 1.15rem;
        font-weight: bold;
        margin-bottom: 5px;
    }
    .movie-genres {
        font-size: 0.85rem;
        color: #a6accd;
    }
    .user-rating-badge {
        margin-top: 10px;
        font-size: 0.9rem;
        color: #ffbd45;
        font-weight: 600;
    }
    .avg-rating-badge {
        margin-top: 10px;
        font-size: 0.88rem;
        color: #4cd137;
        font-weight: 500;
    }
</style>
""", unsafe_allow_html=True)

def fix_title_articles(title: str) -> str:
    """Moves trailing articles in titles back to the front (e.g. 'Matrix, The (1999)' -> 'The Matrix (1999)')."""
    match = re.match(
        r'^(.*?),\s*(The|A|An|Der|Die|Das|Le|La|Les|L\'|El|Los|Las)\b(.*)$',
        title,
        re.IGNORECASE
    )
    if match:
        main_title, article, rest = match.groups()
        space = "" if article.endswith("'") else " "
        return f"{article}{space}{main_title}{rest}"
    return title


def render_movie_card(title: str, genres: str, user_rating: float = None, avg_rating: float = None,
                      rating_count: int = None):
    formatted_title = fix_title_articles(title)
    genres_formatted = genres.replace('|', ' • ')

    badge_html = ""
    if user_rating is not None:
        badge_html = f"<div class='user-rating-badge'>Your rating: ⭐ {user_rating:.1f} / 5.0</div>"
    elif avg_rating is not None and rating_count is not None:
        badge_html = f"<div class='avg-rating-badge'>Avg rating: ⭐ {avg_rating:.2f} / 5.0 ({rating_count:,} ratings)</div>"

    st.markdown(f"""
        <div class="movie-card">
            <div class="movie-title">{formatted_title}</div>
            <div class="movie-genres">{genres_formatted}</div>
            {badge_html}
        </div>
    """, unsafe_allow_html=True)


# Sidebar Navigation
st.sidebar.title("🍿 Hybrid Two-Tower Recommender")
st.sidebar.write("Choose your recommendation mode:")
app_mode = st.sidebar.radio("Navigation", ["For Existing Users", "For New Users (Cold Start)"])

# Existing User Mode
if app_mode == "For Existing Users":
    st.title("Welcome back! 👋")
    st.write("Enter your User ID to get personalized recommendations based on your viewing history.")

    col1, col2 = st.columns([1, 2])
    with col1:
        user_id = st.number_input("User ID", min_value=1, value=2, step=1)
    with col2:
        top_k = st.slider("Number of recommendations", min_value=5, max_value=50, value=10, step=1)

    if st.button("Get Recommendations", type="primary"):
        with st.spinner("Analyzing your preferences..."):
            try:
                # Fetch Top Rated Context
                hist_res = requests.get(f"{API_URL}/users/{user_id}/top-rated", params={"top_k": 5})
                # Fetch Recommendations
                rec_res = requests.get(f"{API_URL}/recommendations/{user_id}", params={"top_k": top_k})

                if hist_res.status_code == 404 or rec_res.status_code == 404:
                    st.error(f"User {user_id} not found in the database. Try another ID (e.g., 1, 2, or 3).")
                else:
                    hist_data = hist_res.json().get("top_rated", [])
                    rec_data = rec_res.json().get("recommendations", [])

                    st.markdown("---")
                    col_hist, col_rec = st.columns(2)

                    with col_hist:
                        st.subheader("Because you liked... 🎬")
                        for movie in hist_data:
                            render_movie_card(
                                title=movie["title"],
                                genres=movie["genres"],
                                user_rating=movie["rating"]
                            )

                    with col_rec:
                        st.subheader("You might also like... 🍿")
                        for movie in rec_data:
                            render_movie_card(
                                title=movie["title"],
                                genres=movie["genres"],
                                avg_rating=movie["avgRating"],
                                rating_count=movie["ratingCount"]
                            )

            except requests.exceptions.ConnectionError:
                st.error("Failed to connect to the API. Is the backend running?")

# Demographic (Cold Start) Mode
elif app_mode == "For New Users (Cold Start)":
    st.title("Tell us about yourself 👤")
    st.write("Don't have an account? No problem! We can recommend movies based on demographic trends.")

    # Mapping dictionaries based on MovieLens 1M spec
    age_map = {
        "Under 18": 1, "18–24": 18, "25–34": 25,
        "35–44": 35, "45–49": 45, "50–55": 50, "56+": 56
    }

    occ_map = {
        "other / not specified": 0, "academic / educator": 1, "artist": 2,
        "office / administrative worker": 3, "student (university / postgraduate)": 4,
        "service worker": 5, "doctor / healthcare worker": 6, "executive / manager": 7,
        "farmer": 8, "homemaker": 9, "school student": 10, "lawyer": 11,
        "programmer": 12, "retired": 13, "sales / marketing worker": 14,
        "scientist": 15, "self-employed": 16, "technical specialist / engineer": 17,
        "skilled worker / craftsman": 18, "unemployed": 19, "writer": 20
    }

    with st.form("demographics_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            gender_display = st.selectbox("Gender", ["Female", "Male"])
            gender = "F" if gender_display == "Female" else "M"
        with col2:
            age_display = st.selectbox("Age Group", list(age_map.keys()))
            age = age_map[age_display]
        with col3:
            occ_display = st.selectbox("Occupation", list(occ_map.keys()))
            occ = occ_map[occ_display]

        top_k = st.slider("Number of recommendations", min_value=5, max_value=50, value=10, step=1)
        submitted = st.form_submit_button("Discover Movies", type="primary")

    if submitted:
        with st.spinner("Finding the best movies for your profile..."):
            try:
                payload = {
                    "gender": gender,
                    "age": age,
                    "occupation": occ,
                }
                rec_res = requests.post(f"{API_URL}/recommendations/demographics", params={"top_k": top_k}, json=payload)

                if rec_res.status_code == 200:
                    rec_data = rec_res.json().get("recommendations", [])
                    st.markdown("---")
                    st.subheader("Top Picks for You 🎯")

                    # Display in a 2-column grid
                    grid_cols = st.columns(2)
                    for idx, movie in enumerate(rec_data):
                        with grid_cols[idx % 2]:
                            render_movie_card(
                                title=movie["title"],
                                genres=movie["genres"],
                                avg_rating=movie["avgRating"],
                                rating_count=movie["ratingCount"]
                            )
                else:
                    st.error(f"Error: {rec_res.text}")

            except requests.exceptions.ConnectionError:
                st.error("Failed to connect to the API. Is the backend running?")