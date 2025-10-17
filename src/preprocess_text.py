# src/preprocess_text.py
import os, re, string, joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

# input/output paths
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "complaints_sample.csv")
OUT_DIR  = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

def clean_text(txt: str) -> str:
    txt = txt.lower()
    txt = re.sub(r"http\S+|www\.\S+", " ", txt)
    txt = re.sub(f"[{re.escape(string.punctuation)}]", " ", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt

def main():
    df = pd.read_csv(DATA_PATH)
    print("Loaded:", df.shape)

    # clean
    df["text_clean"] = df["text"].astype(str).apply(clean_text)

    # split
    X_train, X_test, y_train, y_test = train_test_split(
        df["text_clean"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
    )

    # TF-IDF vectorization
    vectorizer = TfidfVectorizer(
        max_features=10_000,
        ngram_range=(1,2),
        stop_words="english",
        sublinear_tf=True
    )

    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf  = vectorizer.transform(X_test)

    # save
    joblib.dump(vectorizer, os.path.join(OUT_DIR, "tfidf_vectorizer.joblib"))
    joblib.dump((X_train_tfidf, X_test_tfidf, y_train.to_numpy(), y_test.to_numpy()),
                os.path.join(OUT_DIR, "tfidf_data.joblib"))

    print("✅ TF-IDF saved → outputs/tfidf_data.joblib")
    print("Shape:", X_train_tfidf.shape, X_test_tfidf.shape)

if __name__ == "__main__":
    main()
