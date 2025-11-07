
import os
import re
import string
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, accuracy_score
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk_packages = ["punkt", "stopwords", "wordnet", "omw-1.4"]
for pkg in nltk_packages:
    try:
        nltk.data.find(pkg)
    except LookupError:
        nltk.download(pkg)

STOPWORDS = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = [t for t in text.split() if t not in STOPWORDS and len(t) > 1]
    tokens = [lemmatizer.lemmatize(t) for t in tokens]
    return " ".join(tokens)

def main():
    DATA_PATH = os.path.join("data", "emotion.csv")
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    print("Loaded CSV columns:", df.columns.tolist())

   
    text_col = None
    label_col = None
    for c in df.columns:
        lc = c.lower()
        if lc in ("text", "sentence", "content", "review"):
            text_col = c
        elif lc in ("label", "emotion", "sentiment", "target"):
            label_col = c
    if not text_col or not label_col:
        raise ValueError("Could not detect text or label column names. Please check your CSV.")

    df = df[[text_col, label_col]].dropna()
    df = df.rename(columns={text_col: "text", label_col: "label"})
    df["clean_text"] = df["text"].astype(str).apply(clean_text)

  
    if pd.api.types.is_numeric_dtype(df["label"]):
        unique_labels = sorted(df["label"].unique())
        label_map = {int(v): f"label_{i}" for i, v in enumerate(unique_labels)}
        df["label"] = df["label"].map(label_map)
        print("Numeric labels detected. Mapping:", label_map)
    else:
        label_map = None

    X = df["clean_text"].values
    y = df["label"].astype(str).values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=10000, ngram_range=(1, 2))),
        ("clf", LogisticRegression(max_iter=1000))
    ])

    print("Training model...")
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Report:\n", classification_report(y_test, y_pred))

    os.makedirs("models", exist_ok=True)
    joblib.dump(pipeline, "models/emotion_pipeline.joblib")
    if label_map:
        joblib.dump(label_map, "models/label_map.joblib")
    print("✅ Model saved in 'models/' folder")

if __name__ == "__main__":
    main()
