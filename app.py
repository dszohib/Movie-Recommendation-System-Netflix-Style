import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Netflix Movie Recommender", layout="centered")

st.title("🎬 Netflix-Style Movie Recommendation System")
st.write("Choose a movie and get recommendations instantly!")

# Load model files
movies = joblib.load("models/movie_features.pkl")
cosine_sim = joblib.load("models/cosine_similarity.pkl")

# Movie selection dropdown
movie_title = st.selectbox("Select a Movie", movies["title"].values)

def get_recommendations(title, n=10):
    idx = movies[movies["title"] == title].index[0]

    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

    # Get top N similar movies (skip itself)
    sim_scores = sim_scores[1:n+1]

    movie_indices = [i[0] for i in sim_scores]

    return movies.iloc[movie_indices][["title", "genres"]]

if st.button("Recommend Movies"):
    recommendations = get_recommendations(movie_title, n=10)

    st.subheader("⭐ Recommended Movies for You")
    st.dataframe(recommendations)
    