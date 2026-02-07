import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def collaborative_filtering_recommendations(user_id, n_recommendations=10):
    ratings = pd.read_csv("data/processed/ratings.csv")
    movies = pd.read_csv("data/processed/movies.csv")

    # Create user-item matrix
    user_movie_matrix = ratings.pivot_table(index="userId", columns="movieId", values="rating").fillna(0)

    # Similarity between users
    user_similarity = cosine_similarity(user_movie_matrix)
    user_similarity_df = pd.DataFrame(user_similarity, index=user_movie_matrix.index, columns=user_movie_matrix.index)

    # Find similar users
    similar_users = user_similarity_df[user_id].sort_values(ascending=False).index[1:6]

    # Movies watched by similar users
    similar_users_ratings = user_movie_matrix.loc[similar_users].mean(axis=0)

    # Movies already watched by current user
    user_watched = user_movie_matrix.loc[user_id]
    unwatched_movies = user_watched[user_watched == 0].index

    recommendations = similar_users_ratings[unwatched_movies].sort_values(ascending=False).head(n_recommendations)

    recommended_movies = movies[movies["movieId"].isin(recommendations.index)]

    return recommended_movies[["title", "genres"]]

if __name__ == "__main__":
    print(collaborative_filtering_recommendations(user_id=1))
    