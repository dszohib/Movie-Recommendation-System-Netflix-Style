import os
import zipfile
import requests

url = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"

os.makedirs("data/raw", exist_ok=True)

zip_path = "data/raw/movielens.zip"

print("⬇️ Downloading MovieLens dataset...")

response = requests.get(url)
with open(zip_path, "wb") as f:
    f.write(response.content)

print("✅ Download complete!")

print("📦 Extracting dataset...")

with zipfile.ZipFile(zip_path, "r") as zip_ref:
    zip_ref.extractall("data/raw/")

print("✅ Extraction completed!")
print("Dataset extracted inside: data/raw/ml-latest-small/")
