import pandas as pd
import os

def preprocess():
    movies = pd.read_csv("data/raw/ml-latest-small/movies.csv")
    ratings = pd.read_csv("data/raw/ml-latest-small/ratings.csv")

    os.makedirs("data/processed", exist_ok=True)

    movies.to_csv("data/processed/movies.csv", index=False)
    ratings.to_csv("data/processed/ratings.csv", index=False)

    print("✅ Preprocessing Completed!")
    print("Saved movies.csv and ratings.csv in data/processed/")

if __name__ == "__main__":
    preprocess()
    