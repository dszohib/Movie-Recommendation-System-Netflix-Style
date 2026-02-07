import joblib

def save_file(obj, path):
    joblib.dump(obj, path)
    print(f"✅ Saved file at: {path}")

def load_file(path):
    return joblib.load(path)