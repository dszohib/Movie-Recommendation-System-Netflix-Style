import pandas as pd
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from utils import save_file

def train_content_based():
    movies = pd.read_csv("data/processed/movies.csv")

    # Convert genres into text
    movies["genres"] = movies["genres"].replace("(no genres listed)", "")

    tfidf = TfidfVectorizer(stop_words="english")
    tfidf_matrix = tfidf.fit_transform(movies["genres"])

    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

    os.makedirs("models", exist_ok=True)
    save_file(cosine_sim, "models/cosine_similarity.pkl")
    save_file(movies, "models/movie_features.pkl")

    print("✅ Content-Based Model Trained Successfully!")

if __name__ == "__main__":
    train_content_based()
    